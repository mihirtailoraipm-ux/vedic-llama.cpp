#!/usr/bin/env python3
"""
benchmarks/credibility-bench.py — Multi-Model Credibility & 24 GB Mac Stress Benchmark Suite

Runs a reproducible single-model benchmark iteration (designed to be invoked inside
`benchmarks/run-safe-iteration.sh` so every model iteration independently pauses and restores
any scheduled cron jobs and unloads Ollama):

  1. Downloads public Q8_0 GGUF (single file or split shards) with resumable curl.
  2. Calibrates a disjoint imatrix on wiki.train.raw (Metal GPU accelerated).
  3. Optionally verifies exact `--vedic-rotate` Identity Gate (Q8_0 vs rotated Q8_0).
  4. Quantizes identical-imatrix head-to-head variants:
       - Stock Q4_K_M
       - Stock Q2_K
       - Vedic laptop-8gb  (VQ2_H / VQ3_H + super-weight Q4_K)
       - Vedic laptop-16gb (VQ2_H / VQ3_H / Q4_K)
  5. Evaluates Official WikiText-2 PPL (Metal GPU `-ngl 99 -fa 1`), Metal `llama-bench`
     (`pp512` / `tg128`), CPU `llama-bench` (`pp128` / `tg64`), peak RSS, and swap delta.
  6. Evaluates KV Cache compression (`f16` vs `q4_0` vs `kv_nq4_h` vs `kv_nq2_h`) on the
     same model (KV MiB + WikiText-2 PPL at `-c 4096` + projected/measured 16k KV MiB).
  7. Cleans up temporary staging GGUFs immediately after writing the structured JSON report.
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


def run_cmd(cmd: list[str], label: str, timeout_s: int = 1800, measure_rss: bool = True) -> dict:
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
    kv = re.search(r"KV buffer size\s*=\s*([0-9.]+)\s*MiB", output)
    if kv:
        res["kv_mib"] = float(kv.group(1))
    # Sum all KV buffer sizes if hybrid/SWA prints multiple lines
    kv_all = [float(x) for x in re.findall(r"KV buffer size\s*=\s*([0-9.]+)\s*MiB", output)]
    if len(kv_all) > 1:
        res["kv_mib_total"] = round(sum(kv_all), 2)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Model slug, e.g. llama-3.1-8b")
    ap.add_argument("--repo", required=True, help="HF repo, e.g. bartowski/Meta-Llama-3.1-8B-Instruct-GGUF")
    ap.add_argument("--q8-file", required=True, help="Relative path(s) in HF repo, comma-separated for shards")
    ap.add_argument("--arch-note", default="", help="Architecture note (GQA, d_head, norms)")
    ap.add_argument("--wikitest", required=True)
    ap.add_argument("--wikitrain", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunks-ppl", type=int, default=32)
    ap.add_argument("--chunks-imatrix", type=int, default=32)
    ap.add_argument("--chunks-kv", type=int, default=8)
    ap.add_argument("--ctx-kv", type=int, default=2048)
    ap.add_argument("--test-rotate", action="store_true", help="Run Q8_0 vs --vedic-rotate Q8_0 identity gate")
    ap.add_argument("--skip-cpu-bench", action="store_true")
    ap.add_argument("--keep-staging", action="store_true")
    args = ap.parse_args()

    work_dir = Path(args.work_dir).resolve() / args.name
    work_dir.mkdir(parents=True, exist_ok=True)
    wikitest = Path(args.wikitest).resolve()
    wikitrain = Path(args.wikitrain).resolve()
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    qbin = str(BIN_DIR / "llama-quantize")
    pbin = str(BIN_DIR / "llama-perplexity")
    bbin = str(BIN_DIR / "llama-bench")
    ibin = str(BIN_DIR / "llama-imatrix")
    cbin = str(BIN_DIR / "llama-completion")
    t    = str(args.threads)

    report = {
        "model_name": args.name,
        "repo": args.repo,
        "arch_note": args.arch_note,
        "q8_source": args.q8_file,
        "chunks_ppl": args.chunks_ppl,
        "chunks_imatrix": args.chunks_imatrix,
        "ctx_kv": args.ctx_kv,
        "chunks_kv": args.chunks_kv,
        "variants": {},
        "kv_cache": {},
        "rotation_identity": {},
        "generation_sanity": {},
    }

    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    try:
        # 1. Download source Q8_0 GGUF (or shards)
        shard_relpaths = [s.strip() for s in args.q8_file.split(",") if s.strip()]
        local_shards = []
        for rel in shard_relpaths:
            url = f"https://huggingface.co/{args.repo}/resolve/main/{rel}"
            dest = work_dir / Path(rel).name
            if not dest.exists() or dest.stat().st_size < 10_000_000:
                download_file(url, dest)
            local_shards.append(dest)
        src_q8 = local_shards[0]
        report["q8_size_gib"] = round(sum(file_size_gib(p) for p in local_shards), 3)
        save()

        # 2. Extract clean disjoint training text for imatrix (256 KB from wiki.train.raw)
        imat_txt = work_dir / "wiki_train_imat.txt"
        imat_dat = work_dir / "imatrix.gguf"
        if not imat_txt.exists():
            imat_txt.write_text(wikitrain.read_text(encoding="utf-8", errors="ignore")[:262144], encoding="utf-8")

        # Measure Q8_0 baseline PPL on Metal GPU first (also serves as reference)
        r_q8 = run_cmd([
            pbin, "-m", str(src_q8), "-f", str(wikitest),
            "-c", "512", "--chunks", str(args.chunks_ppl),
            "-ngl", "99", "-fa", "on", "-t", t
        ], f"ppl:{args.name}:Q8_0")
        e_q8 = {"size_gib": report["q8_size_gib"], "time_s": r_q8["time_s"], "peak_rss_gib": r_q8["peak_rss_gib"], "swap_delta_mib": r_q8["swap_delta_mib"]}
        if r_q8["rc"] == 0:
            e_q8.update(parse_ppl(r_q8["output"]))
        report["variants"]["Q8_0 (source)"] = e_q8
        save()

        # Optional Rotation Identity Gate on Q8_0
        if args.test_rotate:
            m_rot = work_dir / "model-vedic-rot-q8_0.gguf"
            r_rq = run_cmd([qbin, "--allow-requantize", "--vedic-rotate", str(src_q8), str(m_rot), "Q8_0", t], f"quant:{args.name}:vedic-rot-Q8_0")
            if r_rq["rc"] == 0:
                r_rp = run_cmd([
                    pbin, "-m", str(m_rot), "-f", str(wikitest),
                    "-c", "512", "--chunks", str(min(args.chunks_ppl, 16)),
                    "-ngl", "99", "-fa", "on", "-t", t
                ], f"ppl:{args.name}:vedic-rot-Q8_0")
                r_bp = run_cmd([
                    pbin, "-m", str(src_q8), "-f", str(wikitest),
                    "-c", "512", "--chunks", str(min(args.chunks_ppl, 16)),
                    "-ngl", "99", "-fa", "on", "-t", t
                ], f"ppl:{args.name}:base-Q8_0-id16")
                p_rot  = parse_ppl(r_rp["output"]).get("ppl")
                p_base = parse_ppl(r_bp["output"]).get("ppl")
                report["rotation_identity"] = {
                    "base_ppl_16": p_base,
                    "rot_ppl_16": p_rot,
                    "abs_delta_ppl": round(abs(p_rot - p_base), 5) if (p_rot and p_base) else None,
                    "rc_quant": r_rq["rc"],
                    "rc_ppl": r_rp["rc"],
                }
                if m_rot.exists():
                    m_rot.unlink()
            else:
                report["rotation_identity"] = {"rc_quant": r_rq["rc"], "error": r_rq["output"][-500:]}
            save()

        # 3. Calibrate imatrix on wiki.train.raw (Metal GPU)
        if not imat_dat.exists():
            r_im = run_cmd([
                ibin, "-m", str(src_q8), "-f", str(imat_txt),
                "-o", str(imat_dat), "-c", "512", "--chunks", str(args.chunks_imatrix),
                "-ngl", "99", "-fa", "on", "-t", t
            ], f"imatrix:{args.name}")
            if r_im["rc"] != 0:
                raise RuntimeError(f"imatrix calibration failed for {args.name}")

        # 4. Quantize Stock Q4_K_M, Stock Q2_K, Vedic laptop-8gb, Vedic laptop-16gb (identical imatrix!)
        m_q4km = work_dir / "model-q4_k_m.gguf"
        m_q2k  = work_dir / "model-q2_k.gguf"
        m_l8   = work_dir / "model-vedic-laptop-8gb.gguf"
        m_l16  = work_dir / "model-vedic-laptop-16gb.gguf"

        quant_specs = [
            ("Stock Q4_K_M",      m_q4km, [qbin, "--allow-requantize", "--imatrix", str(imat_dat), str(src_q8), str(m_q4km), "Q4_K_M", t]),
            ("Stock Q2_K",        m_q2k,  [qbin, "--allow-requantize", "--imatrix", str(imat_dat), str(src_q8), str(m_q2k),  "Q2_K",   t]),
            ("Vedic laptop-8gb",  m_l8,   [qbin, "--allow-requantize", "--imatrix", str(imat_dat), "--vedic-preset", "laptop-8gb",  str(src_q8), str(m_l8),  "Q4_K_M", t]),
            ("Vedic laptop-16gb", m_l16,  [qbin, "--allow-requantize", "--imatrix", str(imat_dat), "--vedic-preset", "laptop-16gb", str(src_q8), str(m_l16), "Q4_K_M", t]),
        ]
        for label, mpath, cmd in quant_specs:
            r_q = run_cmd(cmd, f"quant:{args.name}:{label}")
            if r_q["rc"] != 0:
                raise RuntimeError(f"Quantization failed: {label}")

        # Delete huge Q8_0 source immediately after quantization to free disk & RAM page cache
        if not args.keep_staging:
            for p in local_shards:
                if p.exists():
                    p.unlink()

        # 5. Evaluate PPL (Metal), Metal llama-bench, CPU llama-bench for all 4 variants
        for label, mpath in [
            ("Stock Q4_K_M",      m_q4km),
            ("Stock Q2_K",        m_q2k),
            ("Vedic laptop-8gb",  m_l8),
            ("Vedic laptop-16gb", m_l16),
        ]:
            entry = {"size_gib": file_size_gib(mpath)}
            r_p = run_cmd([
                pbin, "-m", str(mpath), "-f", str(wikitest),
                "-c", "512", "--chunks", str(args.chunks_ppl),
                "-ngl", "99", "-fa", "on", "-t", t
            ], f"ppl-metal:{args.name}:{label}")
            entry["ppl_time_s"] = r_p["time_s"]
            entry["peak_rss_gib"] = r_p["peak_rss_gib"]
            entry["swap_delta_mib"] = r_p["swap_delta_mib"]
            if r_p["rc"] == 0:
                entry.update(parse_ppl(r_p["output"]))

            r_bm = run_cmd([
                bbin, "-m", str(mpath), "-ngl", "99", "-fa", "1",
                "-p", "512", "-n", "128", "-r", "3"
            ], f"bench-metal:{args.name}:{label}")
            if r_bm["rc"] == 0:
                bm = parse_bench(r_bm["output"])
                entry["metal_pp512"] = bm.get("pp_tps")
                entry["metal_tg128"] = bm.get("tg_tps")

            if not args.skip_cpu_bench:
                r_bc = run_cmd([
                    bbin, "-m", str(mpath), "-ngl", "0", "-t", t, "-fa", "0",
                    "-p", "128", "-n", "64", "-r", "2"
                ], f"bench-cpu:{args.name}:{label}")
                if r_bc["rc"] == 0:
                    bc = parse_bench(r_bc["output"])
                    entry["cpu_pp128"] = bc.get("pp_tps")
                    entry["cpu_tg64"]  = bc.get("tg_tps")

            report["variants"][label] = entry
            save()

        # 6. KV Cache Compression Comparison on Stock Q4_K_M (isolates pure KV effect) + Vedic laptop-8gb + kv_nq4_h
        kv_specs = [
            ("Q4_K_M + KV f16",      m_q4km, "f16",      "f16"),
            ("Q4_K_M + KV q4_0",     m_q4km, "q4_0",     "q4_0"),
            ("Q4_K_M + KV kv_nq4_h", m_q4km, "kv_nq4_h", "kv_nq4_h"),
            ("Q4_K_M + KV kv_nq2_h", m_q4km, "kv_nq2_h", "kv_nq2_h"),
            ("laptop-8gb + kv_nq4_h",m_l8,   "kv_nq4_h", "kv_nq4_h"),
        ]
        for label, mpath, ctk, ctv in kv_specs:
            r_kv = run_cmd([
                pbin, "-m", str(mpath), "-f", str(wikitest),
                "-c", str(args.ctx_kv), "--chunks", str(args.chunks_kv),
                "-ctk", ctk, "-ctv", ctv,
                "-ngl", "99", "-fa", "on", "-t", t
            ], f"kv-metal:{args.name}:{label}")
            entry = {"ctk": ctk, "ctv": ctv, "ctx": args.ctx_kv, "chunks": args.chunks_kv, "time_s": r_kv["time_s"], "peak_rss_gib": r_kv["peak_rss_gib"]}
            if r_kv["rc"] == 0:
                entry.update(parse_ppl(r_kv["output"]))
            report["kv_cache"][label] = entry
            save()

        # 7. Quick live generation coherence sanity check on Vedic laptop-8gb + kv_nq4_h
        prompt = "Explain in two clear sentences why cache locality improves matrix multiplication speed on modern GPUs:"
        r_gen = run_cmd([
            cbin, "-m", str(m_l8), "-ngl", "99", "-fa", "on", "-no-cnv",
            "-ctk", "kv_nq4_h", "-ctv", "kv_nq4_h",
            "-n", "96", "--temp", "0", "--seed", "42",
            "--no-display-prompt", "-p", prompt
        ], f"gen-sanity:{args.name}:laptop-8gb+kv_nq4_h", timeout_s=180, measure_rss=False)
        report["generation_sanity"] = {
            "rc": r_gen["rc"],
            "sample": r_gen["output"].strip()[-800:],
        }
        save()

        print(f"\n=== COMPLETED CREDIBILITY BENCHMARK FOR {args.name} ===", flush=True)
        return 0
    finally:
        if not args.keep_staging and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
            print(f"[CLEANUP] Removed staging directory {work_dir}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
