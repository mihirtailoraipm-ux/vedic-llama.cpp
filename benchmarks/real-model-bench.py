#!/usr/bin/env python3
"""
benchmarks/real-model-bench.py — Reproducible Real-Model WikiText-2 & Throughput Benchmark Suite

Evaluates a real FP16 GGUF LLM (e.g., Llama-3.2-3B-Instruct-f16.gguf) on official WikiText-2:
  1. Milestone 1: Offline --vedic-rotate FP16 Identity Gate & Long-Context KV Cache
                  (f16 vs q8_0 vs q4_0 vs kv_nq4_h vs kv_nq2_h — RAM + PPL)
  2. Milestone 2: Stock Q4_K_M / Q2_K vs Vyashti-Samashtih presets (laptop-8gb, laptop-16gb)
                  + Vilokanam llama-vedic-calibrate + --vedic-sparse 0.40 (Size + PPL + CPU tok/s)
  3. Milestone 3: Custom-Silicon Emulation on real weights:
                  Exact FP16 vs --vedic-mac nikhilam3_bf16 vs lmul_bf16 vs nikhilam3_fp8 vs lmul_fp8,
                  --vedic-rope triple/bhaskara, --vedic-sfu pade, and live --abft=correct SDC healing.

Usage:
  python3 benchmarks/real-model-bench.py \
      --fp16 models_bench/Llama-3.2-3B-Instruct-f16.gguf \
      --wikitest models_bench/wikitext-2-raw/wiki.test.raw \
      --wikitrain models_bench/wikitext-2-raw/wiki.train.raw \
      --out-dir models_bench \
      --report benchmarks/llama-3.2-3b-wikitext2-report.json
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_DIR   = REPO_ROOT / "build" / "bin"


def run_cmd(cmd: list[str], label: str) -> tuple[int, str, float]:
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    dt = time.perf_counter() - t0
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        print(f"!!! FAILED ({label}, rc={proc.returncode}, {dt:.1f}s):", flush=True)
        print(out[-2000:], flush=True)
    else:
        print(f"    OK ({label}, {dt:.1f}s)", flush=True)
    return proc.returncode, out, dt


def parse_ppl(output: str) -> dict:
    res = {}
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", output)
    if m:
        res["ppl"] = float(m.group(1))
        res["ppl_err"] = float(m.group(2))
    else:
        # Fallback: last running [N]ppl entry
        matches = re.findall(r"\[\d+\]([0-9.]+)", output)
        if matches:
            res["ppl"] = float(matches[-1])
    kv = re.search(r"KV buffer size\s*=\s*([0-9.]+)\s*MiB", output)
    if kv:
        res["kv_mib"] = float(kv.group(1))
    ms = re.search(r"model size\s*=\s*([0-9.]+)\s*GiB", output)
    if ms:
        res["model_gib_log"] = float(ms.group(1))
    bpw = re.search(r"model size\s*=\s*[0-9.]+\s*GiB\s*\(([0-9.]+)\s*BPW\)", output)
    if bpw:
        res["bpw"] = float(bpw.group(1))
    return res


def parse_bench(output: str) -> dict:
    # Parse markdown table rows from llama-bench: | model | size | params | backend | ngl | threads | fa | test | t/s |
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


def file_size_gib(p: Path) -> float:
    return round(p.stat().st_size / (1024 ** 3), 3) if p.exists() else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp16", required=True)
    ap.add_argument("--wikitest", required=True)
    ap.add_argument("--wikitrain", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunks-main", type=int, default=32)
    ap.add_argument("--chunks-kv", type=int, default=8)
    ap.add_argument("--chunks-sim", type=int, default=4)
    ap.add_argument("--ctx-kv", type=int, default=2048)
    ap.add_argument("--skip-sim", action="store_true")
    args = ap.parse_args()

    fp16 = Path(args.fp16).resolve()
    wikitest = Path(args.wikitest).resolve()
    wikitrain = Path(args.wikitrain).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    qbin = str(BIN_DIR / "llama-quantize")
    pbin = str(BIN_DIR / "llama-perplexity")
    bbin = str(BIN_DIR / "llama-bench")
    cbin = str(BIN_DIR / "llama-vedic-calibrate")
    t    = str(args.threads)

    report = {
        "fp16_model": fp16.name,
        "fp16_gib": file_size_gib(fp16),
        "threads": args.threads,
        "chunks_main": args.chunks_main,
        "chunks_kv": args.chunks_kv,
        "ctx_kv": args.ctx_kv,
        "chunks_sim": args.chunks_sim,
        "quant_models": {},
        "kv_cache": {},
        "silicon_sim": {},
    }

    def save():
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # -----------------------------------------------------------------------
    # Step 1: Build Quantized Variants + Calibrate Vilokanam Sparsity
    # -----------------------------------------------------------------------
    m_q4km    = out_dir / "model-q4_k_m.gguf"
    m_q2k     = out_dir / "model-q2_k.gguf"
    m_q40     = out_dir / "model-q4_0.gguf"
    m_vrot_q4 = out_dir / "model-vedic-rot-q4_0.gguf"
    m_vrot_f16 = out_dir / "model-vedic-rot-f16.gguf"
    m_l8      = out_dir / "model-vedic-laptop-8gb.gguf"
    m_l16     = out_dir / "model-vedic-laptop-16gb.gguf"
    m_l16_sp  = out_dir / "model-vedic-laptop-16gb-sparse40.gguf"
    taus_file = out_dir / "vilokanam_taus_p40.txt"

    # Extract 64 KB clean slice from wiki.train.raw for Vilokanam calibration (avoids loading 10 MB string)
    calib_txt = out_dir / "wiki_train_calib.txt"
    if not calib_txt.exists():
        calib_txt.write_text(wikitrain.read_text(encoding="utf-8", errors="ignore")[:65536], encoding="utf-8")

    quant_jobs = [
        ("quant:q4_k_m",     m_q4km,     [qbin, str(fp16), str(m_q4km), "Q4_K_M", t]),
        ("quant:q2_k",       m_q2k,      [qbin, str(fp16), str(m_q2k), "Q2_K", t]),
        ("quant:q4_0",       m_q40,      [qbin, str(fp16), str(m_q40), "Q4_0", t]),
        ("quant:vedic-rot-q4_0", m_vrot_q4, [qbin, "--vedic-rotate", str(fp16), str(m_vrot_q4), "Q4_0", t]),
        ("quant:laptop-8gb", m_l8,       [qbin, "--vedic-preset", "laptop-8gb", str(fp16), str(m_l8), "Q4_K_M", t]),
        ("quant:laptop-16gb",m_l16,      [qbin, "--vedic-preset", "laptop-16gb", str(fp16), str(m_l16), "Q4_K_M", t]),
    ]
    for label, target, cmd in quant_jobs:
        if not target.exists():
            rc, _, _ = run_cmd(cmd, label)
            if rc != 0:
                return 1

    # Calibrate Vilokanam 40% sparsity on wiki.train slice (strictly disjoint from wiki.test!)
    if not taus_file.exists():
        rc, _, _ = run_cmd([cbin, "-m", str(fp16), "-f", str(calib_txt), "-o", str(taus_file), "-p", "0.40", "-n", "1024", "-t", t], "calibrate:vilokanam-40%")
        if rc != 0:
            return 1

    if not m_l16_sp.exists():
        rc, _, _ = run_cmd([
            qbin, "--vedic-preset", "laptop-16gb", "--vedic-sparse", "0.40",
            "--vedic-sparse-file", str(taus_file), str(fp16), str(m_l16_sp), "Q4_K_M", t
        ], "quant:laptop-16gb-sparse40")
        if rc != 0:
            return 1

    # -----------------------------------------------------------------------
    # Step 2: Milestone 2 Weight Quality (WikiText-2 PPL) & CPU tok/s (llama-bench)
    # -----------------------------------------------------------------------
    eval_models = [
        ("FP16 (exact)",                   fp16),
        ("Stock Q4_K_M",                   m_q4km),
        ("Stock Q4_0",                     m_q40),
        ("Vedic-Rotated Q4_0",             m_vrot_q4),
        ("Stock Q2_K",                     m_q2k),
        ("Vedic laptop-8gb",               m_l8),
        ("Vedic laptop-16gb",              m_l16),
        ("Vedic laptop-16gb + Sparse 40%", m_l16_sp),
    ]

    for name, mpath in eval_models:
        entry = {"file": mpath.name, "size_gib": file_size_gib(mpath)}
        entry["compression_vs_fp16"] = round(report["fp16_gib"] / max(entry["size_gib"], 1e-6), 2)

        rc, out, dt = run_cmd([
            pbin, "-m", str(mpath), "-f", str(wikitest),
            "-c", "512", "--chunks", str(args.chunks_main),
            "-ngl", "0", "-t", t, "-fa", "off"
        ], f"ppl:{name}")
        if rc == 0:
            entry.update(parse_ppl(out))
            entry["ppl_time_s"] = round(dt, 1)

        rc_b, out_b, _ = run_cmd([
            bbin, "-m", str(mpath), "-ngl", "0", "-t", t,
            "-fa", "0", "-p", "128", "-n", "64", "-r", "3"
        ], f"bench-cpu:{name}")
        if rc_b == 0:
            entry.update(parse_bench(out_b))

        report["quant_models"][name] = entry
        save()

    # -----------------------------------------------------------------------
    # Step 3: Milestone 1 Offline Rotation FP16 Identity + Long-Context KV Cache
    # -----------------------------------------------------------------------
    if not m_vrot_f16.exists():
        rc, _, _ = run_cmd([qbin, "--vedic-rotate", str(fp16), str(m_vrot_f16), "F16", t], "quant:vedic-rot-f16")
        if rc != 0:
            return 1

    # Verify real-model FP16 Identity Gate & Long-Context KV Cache (CPU -ngl 0 + exact 16k KV RAM check)
    kv_jobs = [
        ("Stock FP16 + KV f16 (baseline)",       fp16,       "f16",      "f16"),
        ("Vedic-Rot FP16 + KV f16 (Identity)",   m_vrot_f16, "f16",      "f16"),
        ("Stock FP16 + KV q8_0",                 fp16,       "q8_0",     "q8_0"),
        ("Stock FP16 + KV q4_0",                 fp16,       "q4_0",     "q4_0"),
        ("Vedic-Rot FP16 + KV kv_nq4_h (4.25b)", m_vrot_f16, "kv_nq4_h", "kv_nq4_h"),
        ("Vedic-Rot FP16 + KV kv_nq2_h (2.25b)", m_vrot_f16, "kv_nq2_h", "kv_nq2_h"),
    ]
    for name, mpath, ctk, ctv in kv_jobs:
        rc, out, dt = run_cmd([
            pbin, "-m", str(mpath), "-f", str(wikitest),
            "-c", str(args.ctx_kv), "--chunks", str(args.chunks_kv),
            "-ctk", ctk, "-ctv", ctv,
            "-ngl", "0", "-t", t, "-fa", "on"
        ], f"kv:{name}")
        entry = {"ctk": ctk, "ctv": ctv, "ctx": args.ctx_kv, "chunks": args.chunks_kv}
        if rc == 0:
            entry.update(parse_ppl(out))
            entry["time_s"] = round(dt, 1)
        report["kv_cache"][name] = entry
        save()

    # Also measure real Metal GPU (-ngl 99) Identity Gate on Stock FP16 vs Vedic-Rot FP16
    for name, mpath in [("Metal Stock FP16", fp16), ("Metal Vedic-Rot FP16", m_vrot_f16)]:
        rc, out, dt = run_cmd([
            pbin, "-m", str(mpath), "-f", str(wikitest),
            "-c", "512", "--chunks", str(args.chunks_main),
            "-ngl", "99", "-t", t, "-fa", "off"
        ], f"metal:{name}")
        entry = {"ngl": 99, "ctx": 512, "chunks": args.chunks_main}
        if rc == 0:
            entry.update(parse_ppl(out))
            entry["time_s"] = round(dt, 1)
        report.setdefault("metal_identity", {})[name] = entry
        save()

    # Delete huge 6.4 GB rotated F16 immediately after KV tests to keep plenty of free disk space
    if m_vrot_f16.exists():
        m_vrot_f16.unlink()

    # -----------------------------------------------------------------------
    # Step 4: Milestone 3 Custom-Silicon Emulation & Live ABFT on Real 3B FP16
    # -----------------------------------------------------------------------
    if not args.skip_sim:
        sim_jobs = [
            ("Exact FP16 (baseline)",       []),
            ("Silicon RoPE: Triple",        ["--vedic-rope", "triple"]),
            ("Silicon RoPE: Bhaskara I",    ["--vedic-rope", "bhaskara"]),
            ("Silicon SFU: Pade-(3,3)",     ["--vedic-sfu",  "pade"]),
            ("ABFT Correct + 25% Live SDC", ["--abft", "correct", "--abft-inject-sdc", "0.25"]),
            ("Silicon MAC: Nikhilam-3 BF16",["--vedic-mac", "nikhilam3_bf16"]),
            ("Silicon MAC: L-Mul BF16",     ["--vedic-mac", "lmul_bf16"]),
            ("Silicon MAC: Nikhilam-3 FP8", ["--vedic-mac", "nikhilam3_fp8"]),
            ("Silicon MAC: L-Mul FP8",      ["--vedic-mac", "lmul_fp8"]),
        ]
        for name, extra in sim_jobs:
            rc, out, dt = run_cmd([
                pbin, "-m", str(fp16), "-f", str(wikitest),
                "-c", "256", "--chunks", str(args.chunks_sim),
                "-ngl", "0", "-t", t, "-fa", "off",
                *extra,
            ], f"sim:{name}")
            entry = {"flags": " ".join(extra), "ctx": 256, "chunks": args.chunks_sim}
            if rc == 0:
                entry.update(parse_ppl(out))
                entry["time_s"] = round(dt, 1)
            report["silicon_sim"][name] = entry
            save()

    print("\n=== ALL REAL-MODEL BENCHMARKS COMPLETED! ===", flush=True)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
