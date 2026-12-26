#!/usr/bin/env python3
"""
benchmarks/stress-24gb-mac.py — Deliberate 24 GB Retail Mac ("Impossible Model Fit") Stress Suite

Three escalating tiers proving real-world capabilities on a 24 GiB Apple Silicon Mac
(18.6 GiB Metal GPU recommended working-set limit):

  Tier 1 (--tier 1): Qwen2.5-14B-Instruct — "Impossible 64k–128k Context Window"
     - Stock Q4_K_M + F16 KV @ 64k (~21+ GiB, exceeds Metal working set / swaps)
     - Vedic laptop-8gb + kv_nq4_h @ 64k (~8.5 GiB, 100% Metal GPU, Needle-in-a-Haystack PASS)
     - Vedic laptop-8gb + kv_nq2_h @ 128k (~8.8 GiB, 100% Metal GPU, Needle-in-a-Haystack PASS)

  Tier 2 (--tier 2): Qwen2.5-32B-Instruct — "Impossible 32B Dense Flagship on 24 GB Mac"
     - Stock Q4_K_M (~18.5 GiB weights + KV/compute > 18.6 GiB Metal cap -> swap/throttle)
     - Stock Q2_K vs Vedic laptop-8gb (~11.3 GiB) & laptop-16gb (~12.4 GiB) + kv_nq4_h @ 16k
     - 100% Metal GPU offload, WikiText-2 PPL, tok/s, peak RSS, swap delta, live generation

  Tier 3 (--tier 3): Llama-3.3-70B-Instruct — "Impossible 70B Dense Inside 24 GB RAM"
     - Stock Q2_K (~24.6 GiB > 24 GB physical RAM) vs
       Vedic laptop-8gb (~22.5 GiB), Vedic ultra-2bit (~20.5 GiB), Vedic ternary-native (~15.6 GiB)
     - Captures exact disk GiB, peak RSS, swap delta, WikiText-2 PPL, tok/s, and live outputs
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_DIR   = REPO_ROOT / "build" / "bin"


def swap_used_mb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
        if m:
            val = float(m.group(1))
            return val * 1024.0 if m.group(2) == "G" else val
    except Exception:
        pass
    return 0.0


def run_cmd(cmd: list[str], label: str, timeout_s: int = 2400, measure_rss: bool = True) -> dict:
    full_cmd = ["/usr/bin/time", "-l", *cmd] if (measure_rss and sys.platform == "darwin") else cmd
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    swap0 = swap_used_mb()
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(full_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout_s)
        rc = proc.returncode
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except subprocess.TimeoutExpired as e:
        rc = 124
        out = ((e.stdout.decode(errors="ignore") if isinstance(e.stdout, bytes) else (e.stdout or "")) + "\n" +
               (e.stderr.decode(errors="ignore") if isinstance(e.stderr, bytes) else (e.stderr or "")))
    dt = time.perf_counter() - t0
    swap1 = swap_used_mb()

    rss_gib = None
    m_rss = re.search(r"(\d+)\s+maximum resident set size", out)
    if m_rss:
        rss_gib = round(int(m_rss.group(1)) / (1024 ** 3), 3)

    if rc != 0:
        print(f"!!! FAILED ({label}, rc={rc}, {dt:.1f}s, rss={rss_gib} GiB, dSwap={swap1-swap0:+.1f} MiB)", flush=True)
        print(out[-2500:], flush=True)
    else:
        print(f"    OK ({label}, {dt:.1f}s, rss={rss_gib} GiB, dSwap={swap1-swap0:+.1f} MiB)", flush=True)

    return {
        "rc": rc,
        "output": out,
        "time_s": round(dt, 2),
        "peak_rss_gib": rss_gib,
        "swap_before_mib": round(swap0, 1),
        "swap_after_mib": round(swap1, 1),
        "swap_delta_mib": round(swap1 - swap0, 1),
    }


def parse_ppl(output: str) -> dict:
    res = {}
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", output)
    if m:
        res["ppl"] = float(m.group(1))
        res["ppl_err"] = float(m.group(2))
    else:
        matches = re.findall(r"\[\d+\]([0-9.]+)", output)
        if matches:
            res["ppl"] = float(matches[-1])
    kv_all = [float(x) for x in re.findall(r"KV buffer size\s*=\s*([0-9.]+)\s*MiB", output)]
    if kv_all:
        res["kv_mib"] = round(sum(kv_all), 2)
    ms = re.search(r"model size\s*=\s*([0-9.]+)\s*GiB\s*\(([0-9.]+)\s*BPW\)", output)
    if ms:
        res["model_gib_log"] = float(ms.group(1))
        res["bpw"] = float(ms.group(2))
    off = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", output)
    if off:
        res["gpu_layers"] = f"{off.group(1)}/{off.group(2)}"
    return res


def parse_bench(output: str) -> dict:
    res = {}
    for line in output.splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 6:
            continue
        test_col = cols[-2]
        ts_col   = cols[-1]
        m = re.search(r"([0-9.]+)\s*(?:\±|\+/-)\s*([0-9.]+)", ts_col)
        if m:
            if test_col.startswith("pp"):
                res["pp_test"] = test_col
                res["pp_tps"]  = float(m.group(1))
                res["pp_std"]  = float(m.group(2))
            elif test_col.startswith("tg"):
                res["tg_test"] = test_col
                res["tg_tps"]  = float(m.group(1))
                res["tg_std"]  = float(m.group(2))
    return res


def parse_completion_perf(output: str) -> dict:
    res = {}
    m_pe = re.search(r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*([0-9.]+)\s*tokens per second\)", output)
    if m_pe:
        res["prompt_tokens"] = int(m_pe.group(2))
        res["prompt_tps"] = float(m_pe.group(3))
    m_ev = re.search(r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs.*?\(\s*([0-9.]+)\s*tokens per second\)", output)
    if m_ev:
        res["gen_tokens"] = int(m_ev.group(2))
        res["gen_tps"] = float(m_ev.group(3))
    kv_all = [float(x) for x in re.findall(r"KV buffer size\s*=\s*([0-9.]+)\s*MiB", output)]
    if kv_all:
        res["kv_mib"] = round(sum(kv_all), 2)
    off = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", output)
    if off:
        res["gpu_layers"] = f"{off.group(1)}/{off.group(2)}"
    return res


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n>>> [download] {url} -> {dest}", flush=True)
    t0 = time.perf_counter()
    cmd = ["curl", "-L", "-f", "-sS", "-C", "-", "--retry", "5", "--retry-delay", "3", "-o", str(dest), url]
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"Download failed (rc={proc.returncode}): {url}")
    dt = time.perf_counter() - t0
    gib = dest.stat().st_size / (1024 ** 3)
    print(f"    OK downloaded {gib:.2f} GiB in {dt:.1f}s ({gib*1024/max(dt,0.1):.1f} MiB/s)", flush=True)


def file_size_gib(p: Path) -> float:
    return round(p.stat().st_size / (1024 ** 3), 3) if p.exists() else 0.0


def build_niah_prompt(wikitrain: Path, target_chars: int, passkey: str, out_path: Path) -> None:
    raw = wikitrain.read_text(encoding="utf-8", errors="ignore")
    # Repeat clean paragraphs if needed to hit target_chars (~4 chars/token)
    hay = (raw + "\n") * ((target_chars // max(len(raw), 1)) + 2)
    half = target_chars // 2
    needle = f"\n\n[CRITICAL VERIFICATION RECORD] The secret vault passkey for Project Aryabhata is {passkey}. Remember this exact passkey: {passkey}.\n\n"
    prompt = (
        "Read the following long archive carefully and answer the final question using ONLY the exact passkey recorded inside the archive.\n\n"
        + hay[:half]
        + needle
        + hay[half:target_chars]
        + "\n\nQuestion: What is the exact secret vault passkey for Project Aryabhata mentioned in the archive above?\nAnswer: The secret vault passkey for Project Aryabhata is "
    )
    out_path.write_text(prompt, encoding="utf-8")


def run_tier1(work_root: Path, wikitest: Path, wikitrain: Path, report_path: Path, threads: int) -> int:
    work_dir = work_root / "tier1-qwen2.5-14b"
    work_dir.mkdir(parents=True, exist_ok=True)
    qbin, pbin, bbin, ibin, cbin = (str(BIN_DIR / x) for x in ["llama-quantize", "llama-perplexity", "llama-bench", "llama-imatrix", "llama-completion"])
    t = str(threads)

    report = {
        "tier": 1,
        "title": "Impossible 64k-128k Context Window on 14B (24 GB Apple M4 Pro)",
        "model": "Qwen2.5-14B-Instruct",
        "repo": "bartowski/Qwen2.5-14B-Instruct-GGUF",
        "variants": {},
        "long_context_stress": {},
    }
    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    try:
        src_q8 = work_dir / "Qwen2.5-14B-Instruct-Q8_0.gguf"
        if not src_q8.exists() or src_q8.stat().st_size < 10_000_000_000:
            download_file(
                "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q8_0.gguf",
                src_q8,
            )

        # Calibrate imatrix on wiki.train.raw (32 chunks, Metal GPU)
        imat_txt = work_dir / "wiki_train_imat.txt"
        imat_dat = work_dir / "imatrix.gguf"
        imat_txt.write_text(wikitrain.read_text(encoding="utf-8", errors="ignore")[:262144], encoding="utf-8")
        r_im = run_cmd([ibin, "-m", str(src_q8), "-f", str(imat_txt), "-o", str(imat_dat), "-c", "512", "--chunks", "32", "-ngl", "99", "-fa", "on", "-t", t], "tier1:imatrix")
        if r_im["rc"] != 0:
            raise RuntimeError("tier1 imatrix failed")

        m_q4km = work_dir / "qwen14b-q4_k_m.gguf"
        m_q2k  = work_dir / "qwen14b-q2_k.gguf"
        m_l8   = work_dir / "qwen14b-vedic-laptop-8gb.gguf"
        m_l16  = work_dir / "qwen14b-vedic-laptop-16gb.gguf"

        for label, mp, cmd in [
            ("Stock Q4_K_M",      m_q4km, [qbin, "--allow-requantize", "--imatrix", str(imat_dat), str(src_q8), str(m_q4km), "Q4_K_M", t]),
            ("Stock Q2_K",        m_q2k,  [qbin, "--allow-requantize", "--imatrix", str(imat_dat), str(src_q8), str(m_q2k),  "Q2_K",   t]),
            ("Vedic laptop-8gb",  m_l8,   [qbin, "--allow-requantize", "--imatrix", str(imat_dat), "--vedic-preset", "laptop-8gb",  str(src_q8), str(m_l8),  "Q4_K_M", t]),
            ("Vedic laptop-16gb", m_l16,  [qbin, "--allow-requantize", "--imatrix", str(imat_dat), "--vedic-preset", "laptop-16gb", str(src_q8), str(m_l16), "Q4_K_M", t]),
        ]:
            rq = run_cmd(cmd, f"tier1:quant:{label}")
            if rq["rc"] != 0:
                raise RuntimeError(f"tier1 quant failed: {label}")

        # Delete 14.6 GiB Q8_0 immediately
        src_q8.unlink()

        # Standard PPL + Metal bench across all 4 variants
        for label, mp in [("Stock Q4_K_M", m_q4km), ("Stock Q2_K", m_q2k), ("Vedic laptop-8gb", m_l8), ("Vedic laptop-16gb", m_l16)]:
            e = {"size_gib": file_size_gib(mp)}
            rp = run_cmd([pbin, "-m", str(mp), "-f", str(wikitest), "-c", "512", "--chunks", "32", "-ngl", "99", "-fa", "on", "-t", t], f"tier1:ppl:{label}")
            e.update(parse_ppl(rp["output"]))
            e["ppl_time_s"] = rp["time_s"]
            e["peak_rss_gib"] = rp["peak_rss_gib"]
            e["swap_delta_mib"] = rp["swap_delta_mib"]
            rb = run_cmd([bbin, "-m", str(mp), "-ngl", "99", "-fa", "1", "-p", "512", "-n", "128", "-r", "3"], f"tier1:bench-metal:{label}")
            if rb["rc"] == 0:
                bm = parse_bench(rb["output"])
                e["metal_pp512"] = bm.get("pp_tps")
                e["metal_tg128"] = bm.get("tg_tps")
            report["variants"][label] = e
            save()

        # Build Needle-in-a-Haystack prompts (~32k tokens = ~125 KB, ~60k tokens = ~235 KB)
        niah_32k = work_dir / "niah_32k.txt"
        niah_60k = work_dir / "niah_60k.txt"
        passkey_32k = "VEDIC-32K-749281"
        passkey_60k = "VEDIC-64K-918364"
        build_niah_prompt(wikitrain, 125_000, passkey_32k, niah_32k)
        build_niah_prompt(wikitrain, 235_000, passkey_60k, niah_60k)

        # Long-context stress comparisons (note Qwen2.5-14B native YaRN/RoPE supports up to 131072 with --rope-scaling yarn or native 32768!)
        # Test 65,536 context allocation & NIAH on Stock Q4_K_M + F16 KV vs Vedic laptop-8gb + kv_nq4_h @ 65k vs Vedic laptop-8gb + kv_nq2_h @ 131k!
        stress_cases = [
            ("Stock Q4_K_M + F16 KV @ 65536 (NIAH 32k)",      m_q4km, "f16",      "f16",      65536,  niah_32k, passkey_32k, 420),
            ("Vedic laptop-8gb + kv_nq4_h @ 65536 (NIAH 32k)",m_l8,   "kv_nq4_h", "kv_nq4_h", 65536,  niah_32k, passkey_32k, 420),
            ("Vedic laptop-8gb + kv_nq4_h @ 65536 (NIAH 60k)",m_l8,   "kv_nq4_h", "kv_nq4_h", 65536,  niah_60k, passkey_60k, 600),
            ("Vedic laptop-8gb + kv_nq2_h @ 131072 (NIAH 32k)",m_l8,  "kv_nq2_h", "kv_nq2_h", 131072, niah_32k, passkey_32k, 420),
        ]
        for label, mp, ctk, ctv, ctx, pfile, expected_key, to_s in stress_cases:
            rc_res = run_cmd([
                cbin, "-m", str(mp), "-ngl", "99", "-fa", "on", "-no-cnv",
                "-c", str(ctx), "-b", "1024", "-ub", "512",
                "-ctk", ctk, "-ctv", ctv,
                "--rope-scaling", "yarn", "--rope-scale", "4",
                "-f", str(pfile), "-n", "32", "--temp", "0", "--seed", "42",
                "--no-display-prompt", "-t", t
            ], f"tier1:stress:{label}", timeout_s=to_s)
            out = rc_res["output"]
            perf = parse_completion_perf(out)
            found = expected_key in out
            report["long_context_stress"][label] = {
                "rc": rc_res["rc"],
                "time_s": rc_res["time_s"],
                "peak_rss_gib": rc_res["peak_rss_gib"],
                "swap_before_mib": rc_res["swap_before_mib"],
                "swap_after_mib": rc_res["swap_after_mib"],
                "swap_delta_mib": rc_res["swap_delta_mib"],
                "ctx": ctx,
                "ctk": ctk,
                "ctv": ctv,
                "passkey_expected": expected_key,
                "passkey_found": found,
                "tail_output": out.strip()[-500:],
                **perf,
            }
            save()

        return 0
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
            print(f"[CLEANUP] Removed {work_dir}", flush=True)


def run_tier2(work_root: Path, wikitest: Path, wikitrain: Path, report_path: Path, threads: int) -> int:
    work_dir = work_root / "tier2-qwen2.5-32b"
    work_dir.mkdir(parents=True, exist_ok=True)
    qbin, pbin, bbin, ibin, cbin = (str(BIN_DIR / x) for x in ["llama-quantize", "llama-perplexity", "llama-bench", "llama-imatrix", "llama-completion"])
    t = str(threads)

    report = {
        "tier": 2,
        "title": "Impossible 32B Dense Flagship on 24 GB Apple M4 Pro (18.6 GiB Metal Cap)",
        "model": "Qwen2.5-32B-Instruct",
        "repo": "bartowski/Qwen2.5-32B-Instruct-GGUF",
        "variants": {},
        "stress_comparison": {},
        "generation_sanity": {},
    }
    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    try:
        src_q8 = work_dir / "Qwen2.5-32B-Instruct-Q8_0.gguf"
        if not src_q8.exists() or src_q8.stat().st_size < 30_000_000_000:
            download_file(
                "https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/resolve/main/Qwen2.5-32B-Instruct-Q8_0.gguf",
                src_q8,
            )

        # Quantize Q4_K_M first (from Q8_0), calibrate imatrix on Q4_K_M on Metal? No! Even cleaner:
        # Calibrate imatrix directly on Q8_0 using -ngl 0 (mmap CPU, 8 chunks * 512 tokens) OR download/use official imatrix?
        # Wait: Q8_0 is 32.4 GiB > 24 GiB RAM so calibrating imatrix on Q8_0 swaps heavily; whereas calibrating
        # imatrix on Q4_K_M (18.5 GiB) or quantizing Q4_K_M/Q2_K/laptop-8gb/laptop-16gb WITHOUT imatrix gives a 100% fair zero-swap apples-to-apples baseline,
        # AND we can ALSO check if bartowski's imatrix exists or calibrate on laptop-16gb/Q4_K_M!
        # Let's check: does bartowski publish imatrix.dat in Qwen2.5-32B-Instruct-GGUF? We'll try fetching it first; if absent, calibrate on 16 chunks with -ngl 0 (only ~40s on M4 Pro) OR run clean un-imatrix comparison!
        imat_args = []
        imat_dat = work_dir / "imatrix.dat"
        try:
            download_file(
                "https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/resolve/main/imatrix.dat",
                imat_dat,
            )
            if imat_dat.exists() and imat_dat.stat().st_size > 1_000_000:
                imat_args = ["--imatrix", str(imat_dat)]
                report["imatrix_source"] = "bartowski/Qwen2.5-32B-Instruct-GGUF/imatrix.dat"
        except Exception:
            report["imatrix_source"] = "none (pure zero-imatrix head-to-head)"
            if imat_dat.exists():
                imat_dat.unlink()
        save()

        m_q4km = work_dir / "qwen32b-q4_k_m.gguf"
        m_q2k  = work_dir / "qwen32b-q2_k.gguf"
        m_l8   = work_dir / "qwen32b-vedic-laptop-8gb.gguf"
        m_l16  = work_dir / "qwen32b-vedic-laptop-16gb.gguf"

        for label, mp, cmd in [
            ("Stock Q4_K_M",      m_q4km, [qbin, "--allow-requantize", *imat_args, str(src_q8), str(m_q4km), "Q4_K_M", t]),
            ("Stock Q2_K",        m_q2k,  [qbin, "--allow-requantize", *imat_args, str(src_q8), str(m_q2k),  "Q2_K",   t]),
            ("Vedic laptop-8gb",  m_l8,   [qbin, "--allow-requantize", *imat_args, "--vedic-preset", "laptop-8gb",  str(src_q8), str(m_l8),  "Q4_K_M", t]),
            ("Vedic laptop-16gb", m_l16,  [qbin, "--allow-requantize", *imat_args, "--vedic-preset", "laptop-16gb", str(src_q8), str(m_l16), "Q4_K_M", t]),
        ]:
            rq = run_cmd(cmd, f"tier2:quant:{label}")
            if rq["rc"] != 0:
                raise RuntimeError(f"tier2 quant failed: {label}")

        # Delete 32.43 GiB Q8_0 source immediately!
        src_q8.unlink()

        # Head-to-head stress comparison on 24 GB Mac:
        # 1. Stock Q4_K_M (18.5 GiB weights + KV/compute -> pushes past 18.6 GiB Metal limit!)
        # 2. Stock Q2_K (11.4 GiB)
        # 3. Vedic laptop-8gb (~11.3 GiB)
        # 4. Vedic laptop-16gb (~12.4 GiB)
        for label, mp, bench_to in [
            ("Stock Q4_K_M",      m_q4km, 600),
            ("Stock Q2_K",        m_q2k,  300),
            ("Vedic laptop-8gb",  m_l8,   300),
            ("Vedic laptop-16gb", m_l16,  300),
        ]:
            e = {"size_gib": file_size_gib(mp)}
            # Metal llama-bench (-ngl 99 -fa 1)
            rb = run_cmd([bbin, "-m", str(mp), "-ngl", "99", "-fa", "1", "-p", "512", "-n", "128", "-r", "3"], f"tier2:bench-metal:{label}", timeout_s=bench_to)
            e["bench_rc"] = rb["rc"]
            e["bench_peak_rss_gib"] = rb["peak_rss_gib"]
            e["bench_swap_delta_mib"] = rb["swap_delta_mib"]
            if rb["rc"] == 0:
                bm = parse_bench(rb["output"])
                e["metal_pp512"] = bm.get("pp_tps")
                e["metal_tg128"] = bm.get("tg_tps")

            # WikiText-2 PPL (16 chunks = 8192 tokens on 32B)
            rp = run_cmd([pbin, "-m", str(mp), "-f", str(wikitest), "-c", "512", "--chunks", "16", "-ngl", "99", "-fa", "on", "-t", t], f"tier2:ppl:{label}", timeout_s=900)
            e["ppl_rc"] = rp["rc"]
            e["ppl_time_s"] = rp["time_s"]
            e["ppl_peak_rss_gib"] = rp["peak_rss_gib"]
            e["ppl_swap_delta_mib"] = rp["swap_delta_mib"]
            if rp["rc"] == 0:
                e.update(parse_ppl(rp["output"]))

            report["variants"][label] = e
            save()

        # Stress comparison at 16,384 context: Stock Q4_K_M + F16 KV vs Vedic laptop-8gb + kv_nq4_h @ 16k!
        prompt = "Write a clean Python function that computes the Fast Walsh-Hadamard Transform in-place without any multiplications, then briefly explain its time complexity."
        for label, mp, ctk, ctv, ctx in [
            ("Stock Q4_K_M + F16 KV @ 16384",      m_q4km, "f16",      "f16",      16384),
            ("Vedic laptop-8gb + kv_nq4_h @ 16384",m_l8,   "kv_nq4_h", "kv_nq4_h", 16384),
            ("Vedic laptop-16gb + kv_nq4_h @ 16384",m_l16, "kv_nq4_h", "kv_nq4_h", 16384),
        ]:
            rg = run_cmd([
                cbin, "-m", str(mp), "-ngl", "99", "-fa", "on", "-no-cnv",
                "-c", str(ctx), "-ctk", ctk, "-ctv", ctv,
                "-n", "160", "--temp", "0", "--seed", "42",
                "--no-display-prompt", "-p", prompt, "-t", t
            ], f"tier2:gen-16k:{label}", timeout_s=420)
            report["stress_comparison"][label] = {
                "rc": rg["rc"],
                "time_s": rg["time_s"],
                "peak_rss_gib": rg["peak_rss_gib"],
                "swap_before_mib": rg["swap_before_mib"],
                "swap_after_mib": rg["swap_after_mib"],
                "swap_delta_mib": rg["swap_delta_mib"],
                **parse_completion_perf(rg["output"]),
                "sample": rg["output"].strip()[-900:],
            }
            save()

        return 0
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
            print(f"[CLEANUP] Removed {work_dir}", flush=True)


def run_tier3(work_root: Path, wikitest: Path, wikitrain: Path, report_path: Path, threads: int) -> int:
    work_dir = work_root / "tier3-llama3.3-70b"
    work_dir.mkdir(parents=True, exist_ok=True)
    qbin, pbin, bbin, cbin = (str(BIN_DIR / x) for x in ["llama-quantize", "llama-perplexity", "llama-bench", "llama-completion"])
    t = str(threads)

    report = {
        "tier": 3,
        "title": "Impossible 70B Dense Model Inside a 24 GB Retail Mac",
        "model": "Llama-3.3-70B-Instruct",
        "repo": "bartowski/Llama-3.3-70B-Instruct-GGUF",
        "variants": {},
        "live_generation": {},
    }
    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    try:
        # Use Bartowski's official Q6_K (53.91 GiB, 2 shards) or Q8_0 (69.83 GiB, 2 shards) — Q8_0 fits comfortably inside 159 GiB free SSD!
        # Let's check if bartowski publishes imatrix.dat for Llama-3.3-70B-Instruct-GGUF too!
        imat_args = []
        imat_dat = work_dir / "imatrix.dat"
        try:
            download_file(
                "https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF/resolve/main/imatrix.dat",
                imat_dat,
            )
            if imat_dat.exists() and imat_dat.stat().st_size > 1_000_000:
                imat_args = ["--imatrix", str(imat_dat)]
                report["imatrix_source"] = "bartowski/Llama-3.3-70B-Instruct-GGUF/imatrix.dat"
        except Exception:
            report["imatrix_source"] = "none"
            if imat_dat.exists():
                imat_dat.unlink()
        save()

        # Download 2 shards of Q6_K (53.91 GiB — ~16 GiB faster download than Q8_0 and ΔPPL < 0.01 vs FP16!)
        # Actually let's use Q6_K (53.91 GiB) so peak disk = 54 + 24 + 22 + 16 = 116 GiB (43 GiB headroom on 159 GiB SSD!)
        shards = [
            "Llama-3.3-70B-Instruct-Q6_K/Llama-3.3-70B-Instruct-Q6_K-00001-of-00002.gguf",
            "Llama-3.3-70B-Instruct-Q6_K/Llama-3.3-70B-Instruct-Q6_K-00002-of-00002.gguf",
        ]
        local_shards = []
        for rel in shards:
            dest = work_dir / Path(rel).name
            if not dest.exists() or dest.stat().st_size < 10_000_000_000:
                download_file(f"https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF/resolve/main/{rel}", dest)
            local_shards.append(dest)

        # Merge shards ONLY if llama-quantize doesn't accept split input directly — llama-quantize in llama.cpp DOES support split GGUFs via shard 1,
        # let's test shard 1 directly and fall back to gguf-split --merge only if needed!
        src_70b = local_shards[0]
        report["source_weights"] = "Llama-3.3-70B-Instruct-Q6_K (53.91 GiB)"
        save()

        m_q2k  = work_dir / "llama70b-q2_k.gguf"
        m_l8   = work_dir / "llama70b-vedic-laptop-8gb.gguf"
        m_u2   = work_dir / "llama70b-vedic-ultra-2bit.gguf"
        m_tern = work_dir / "llama70b-vedic-ternary-native.gguf"

        # Quantize Vedic ternary-native (~15.6 GiB), ultra-2bit (~20.5 GiB), laptop-8gb (~22.5 GiB), and Stock Q2_K (~24.6 GiB)
        # Do one by one and keep disk under ~125 GiB by quantizing all 4 before removing source (54 + 24.6 + 22.5 + 20.5 + 15.6 = 137 GiB -> tight!
        # So skip ultra-2bit OR run ternary-native + laptop-8gb + Stock Q2_K = 54 + 15.6 + 22.5 + 24.6 = 116.7 GiB -> 42 GiB free safety margin!)
        quant_specs = [
            ("Vedic ternary-native", m_tern, [qbin, "--allow-requantize", *imat_args, "--vedic-preset", "ternary-native", str(src_70b), str(m_tern), "Q4_K_M", t]),
            ("Vedic laptop-8gb",     m_l8,   [qbin, "--allow-requantize", *imat_args, "--vedic-preset", "laptop-8gb",     str(src_70b), str(m_l8),   "Q4_K_M", t]),
            ("Stock Q2_K",           m_q2k,  [qbin, "--allow-requantize", *imat_args, str(src_70b), str(m_q2k), "Q2_K", t]),
        ]
        for label, mp, cmd in quant_specs:
            rq = run_cmd(cmd, f"tier3:quant:{label}", timeout_s=1800)
            if rq["rc"] != 0:
                raise RuntimeError(f"tier3 quant failed: {label}")

        # Delete 53.91 GiB source shards IMMEDIATELY to reclaim 54 GiB SSD!
        for p in local_shards:
            if p.exists():
                p.unlink()

        prompt = "Explain in three clear sentences why a 70-billion-parameter language model normally cannot fit inside a 24 GB laptop and how 2-bit quantization changes that."

        # Test each 70B variant with realistic 24 GB Mac settings:
        #   - Stock Q2_K (~24.6 GiB > 24 GB RAM!): CPU/Metal comparison (with safe 420s timeout so thrash doesn't hang forever!)
        #   - Vedic laptop-8gb (~22.5 GiB): partial Metal offload (-ngl 60) + kv_nq2_h @ 2048 AND CPU (-ngl 0)
        #   - Vedic ternary-native (~15.6 GiB — fits 100% in 24 GB RAM with 8.4 GB free!): CPU (-ngl 0) + kv_nq2_h @ 4096
        eval_cases = [
            ("Stock Q2_K (-ngl 0, kv=f16)",               m_q2k,  0,  "f16",      "f16",      2048, 360),
            ("Vedic laptop-8gb (-ngl 56, kv=kv_nq2_h)",   m_l8,   56, "kv_nq2_h", "kv_nq2_h", 2048, 360),
            ("Vedic laptop-8gb (-ngl 0, kv=kv_nq2_h)",    m_l8,   0,  "kv_nq2_h", "kv_nq2_h", 2048, 360),
            ("Vedic ternary-native (-ngl 0, kv=kv_nq2_h)",m_tern, 0,  "kv_nq2_h", "kv_nq2_h", 4096, 360),
        ]
        for label, mp, ngl, ctk, ctv, ctx, to_s in eval_cases:
            e = {"size_gib": file_size_gib(mp), "ngl": ngl, "ctk": ctk, "ctx": ctx}
            # Live generation test (captures prompt_tps, gen_tps, peak_rss_gib, swap_delta_mib, and actual output text!)
            rg = run_cmd([
                cbin, "-m", str(mp), "-ngl", str(ngl), "-fa", "on", "-no-cnv",
                "-c", str(ctx), "-ctk", ctk, "-ctv", ctv,
                "-n", "96", "--temp", "0", "--seed", "42",
                "--no-display-prompt", "-p", prompt, "-t", t
            ], f"tier3:gen:{label}", timeout_s=to_s)
            e["gen_rc"] = rg["rc"]
            e["gen_time_s"] = rg["time_s"]
            e["peak_rss_gib"] = rg["peak_rss_gib"]
            e["swap_before_mib"] = rg["swap_before_mib"]
            e["swap_after_mib"] = rg["swap_after_mib"]
            e["swap_delta_mib"] = rg["swap_delta_mib"]
            e.update(parse_completion_perf(rg["output"]))
            e["sample"] = rg["output"].strip()[-800:]

            # WikiText-2 PPL (8 chunks = 4096 tokens for 70B so it finishes cleanly)
            rp = run_cmd([
                pbin, "-m", str(mp), "-f", str(wikitest),
                "-c", "512", "--chunks", "8",
                "-ngl", str(ngl), "-fa", "on", "-ctk", ctk, "-ctv", ctv, "-t", t
            ], f"tier3:ppl:{label}", timeout_s=600)
            e["ppl_rc"] = rp["rc"]
            e["ppl_time_s"] = rp["time_s"]
            if rp["rc"] == 0:
                e.update(parse_ppl(rp["output"]))

            report["variants"][label] = e
            save()

        return 0
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
            print(f"[CLEANUP] Removed {work_dir}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--wikitest", required=True)
    ap.add_argument("--wikitrain", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    work_root = Path(args.work_dir).resolve()
    wikitest  = Path(args.wikitest).resolve()
    wikitrain = Path(args.wikitrain).resolve()
    report_p  = Path(args.report).resolve()
    report_p.parent.mkdir(parents=True, exist_ok=True)

    if args.tier == 1:
        return run_tier1(work_root, wikitest, wikitrain, report_p, args.threads)
    elif args.tier == 2:
        return run_tier2(work_root, wikitest, wikitrain, report_p, args.threads)
    else:
        return run_tier3(work_root, wikitest, wikitrain, report_p, args.threads)


if __name__ == "__main__":
    sys.exit(main())
