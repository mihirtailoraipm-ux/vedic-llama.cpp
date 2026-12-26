#!/usr/bin/env python3
"""
benchmarks/vedic-bench.py — Unified Milestone 1/2/3 Reproducible Benchmark & Verification Suite

Runs every automated Milestone 1, 2, and 3 verification + micro-benchmark binary in
vedic-llama.cpp, captures live measured metrics from this machine, and writes
JSON and Markdown reports (e.g., benchmarks/report_v1.md).

Usage:
  python3 benchmarks/vedic-bench.py --milestone all --markdown benchmarks/report_v1.md
  python3 benchmarks/vedic-bench.py --milestone 1
  python3 benchmarks/vedic-bench.py --milestone 2 --json benchmarks/m2.json
"""

import argparse
import datetime
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def get_system_info() -> dict:
    info = {
        "os": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cores": os.cpu_count() or 0,
        "ram_gib": None,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    try:
        if info["os"] == "Darwin":
            info["cpu"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            info["ram_gib"] = round(mem_bytes / (1024 ** 3), 1)
        elif info["os"] == "Linux":
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        info["cpu"] = line.split(":", 1)[1].strip()
                        break
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        info["ram_gib"] = round(kb / (1024 ** 2), 1)
                        break
    except Exception:
        pass
    return info


def run_step(name: str, cmd: list[str], cwd: Path) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    dt = time.perf_counter() - t0
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    pass_lines = [ln.strip() for ln in combined.splitlines() if "[PASS]" in ln or "PASS" in ln or "PERF" in ln]
    def rel_cmd(cmd_list: list[str]) -> str:
        parts = []
        root_str = str(REPO_ROOT) + os.sep
        for tok in cmd_list:
            if tok == sys.executable:
                parts.append("python3")
            elif tok.startswith(root_str):
                parts.append(tok[len(root_str):])
            else:
                parts.append(tok)
        return " ".join(parts)

    return {
        "name": name,
        "cmd": rel_cmd(cmd),
        "returncode": proc.returncode,
        "passed": proc.returncode == 0,
        "elapsed_s": round(dt, 3),
        "highlights": pass_lines[:16],
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def extract_key_metrics(results: list[dict]) -> dict:
    blob = "\n".join(r["stdout"] + "\n" + r["stderr"] for r in results)
    metrics = {}

    patterns = {
        "fwht_4096_gbs":       r"block=256.*?([0-9]+\.[0-9]+)\s*GB/s",
        "kv_nq4_h_snr_db":     r"KV_NQ4_H\s+SNR:\s*([0-9]+\.[0-9]+)\s*dB",
        "q4_0_kv_snr_db":      r"Q4_0\s+SNR:\s*([0-9]+\.[0-9]+)\s*dB",
        "vq2_h_gemv_ms":       r"VQ2_H.*?([0-9]+\.[0-9]+)\s*ms",
        "q4_k_gemv_ms":        r"Q4_K.*?([0-9]+\.[0-9]+)\s*ms",
        "sparse_axpy_speedup": r"speedup\s*=\s*([0-9]+\.[0-9]+)x",
        "metal_max_diff":      r"MTL0.*?max_diff\s*=\s*([0-9eE.+\-]+)",
        "abft_live_cos":       r"checked=\d+ GEMMs.*?cos=([0-9]+\.[0-9]+)",
        "nikhilam3_dot_snr":   r"Nikhilam-3 BF16.*?([0-9]+\.[0-9]+)\s*dB",
        "lmul_dot_snr":        r"L-Mul\s+BF16.*?([0-9]+\.[0-9]+)\s*dB",
        "rtl_match_ratio":     r"vedic_nikhilam3_bf16_mul:\s*(\d+/\d+)",
    }
    for k, pat in patterns.items():
        m = re.search(pat, blob)
        if m:
            metrics[k] = m.group(1)
    return metrics


def format_markdown(sysinfo: dict, results: list[dict], metrics: dict, milestone: str) -> str:
    n_pass = sum(1 for r in results if r["passed"])
    lines = [
        f"# `vedic-llama.cpp` Verification & Benchmark Report (Milestone: `{milestone}`)",
        "",
        f"- **Generated:** {sysinfo['timestamp_utc']}",
        f"- **Hardware:** `{sysinfo['cpu']}` ({sysinfo['cores']} logical cores, {sysinfo['ram_gib']} GiB RAM, `{sysinfo['os']} {sysinfo['arch']}`)",
        f"- **Suite Status:** **{n_pass}/{len(results)} PASSED**",
        "",
        "## Execution Summary",
        "",
        "| Suite | Status | Runtime (s) | Key Verified Output |",
        "|---|---|---:|---|",
    ]
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        hl = "; ".join(r["highlights"][:2]).replace("|", "\\|")
        if len(hl) > 140:
            hl = hl[:137] + "..."
        lines.append(f"| `{r['name']}` | **{status}** | {r['elapsed_s']:.3f} | {hl} |")

    lines.append("")
    lines.append("## Detailed Highlights per Suite")
    lines.append("")
    for r in results:
        lines.append(f"### `{r['name']}` ({'PASS' if r['passed'] else 'FAIL'}, {r['elapsed_s']:.3f}s)")
        lines.append("```text")
        out_lines = [ln for ln in r["stdout"].splitlines() if ln.strip()]
        # Keep output concise for large upstream suites
        if len(out_lines) > 25:
            out_lines = out_lines[:10] + ["..."] + out_lines[-12:]
        lines.extend(out_lines)
        lines.append("```")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="vedic-llama.cpp unified benchmark & verification runner")
    ap.add_argument("--milestone", choices=["1", "2", "3", "all"], default="all")
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--markdown", dest="md_out", default=None)
    args = ap.parse_args()

    bin_dir = (REPO_ROOT / args.build_dir / "bin").resolve()
    exe_suffix = ".exe" if platform.system() == "Windows" else ""

    def bin_path(name: str) -> str:
        p = bin_dir / f"{name}{exe_suffix}"
        if not p.exists():
            alt = bin_dir / "Release" / f"{name}{exe_suffix}"
            if alt.exists():
                return str(alt)
        return str(p)

    plan: list[tuple[str, list[str]]] = []
    if args.milestone in ("1", "all"):
        plan += [
            ("m1:test-vedic-math",    [bin_path("test-vedic-math")]),
            ("m1:test-vedic-quants",  [bin_path("test-vedic-quants")]),
            ("m1:test-vedic-ggml-op", [bin_path("test-vedic-ggml-op")]),
            ("m1:test-vedic-e2e-m1",  [bin_path("test-vedic-e2e-m1")]),
        ]
    if args.milestone in ("2", "all"):
        plan += [
            ("m2:test-vedic-e2e-m2",  [bin_path("test-vedic-e2e-m2")]),
        ]
    if args.milestone in ("3", "all"):
        plan += [
            ("m3:test-vedic-abft",        [bin_path("test-vedic-abft")]),
            ("m3:test-vedic-sim",         [bin_path("test-vedic-sim")]),
            ("m3:test-vedic-e2e-m3",      [bin_path("test-vedic-e2e-m3")]),
            ("m3:test-rtl-equivalence",   [sys.executable, str(REPO_ROOT / "tests" / "test-rtl-equivalence.py")]),
        ]
    if args.milestone == "all":
        plan += [
            ("upstream:test-quantize-fns", [bin_path("test-quantize-fns")]),
            ("upstream:test-gguf",         [bin_path("test-gguf")]),
        ]

    sysinfo = get_system_info()
    print(f"=== vedic-llama.cpp Benchmark & Verification Suite (milestone={args.milestone}) ===")
    print(f"Host: {sysinfo['cpu']} ({sysinfo['cores']} cores, {sysinfo['ram_gib']} GiB, {sysinfo['os']} {sysinfo['arch']})")

    results = []
    for name, cmd in plan:
        r = run_step(name, cmd, REPO_ROOT)
        results.append(r)
        tag = "PASS" if r["passed"] else "FAIL"
        print(f"  [{tag}] {name:<28s} ({r['elapsed_s']:.3f}s)")
        if not r["passed"]:
            print(r["stdout"][-1000:])
            print(r["stderr"][-1000:])

    metrics = extract_key_metrics(results)
    n_pass = sum(1 for r in results if r["passed"])
    print(f"\nSummary: {n_pass}/{len(results)} suites passed.")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "system": sysinfo,
            "milestone": args.milestone,
            "summary": {"passed": n_pass, "total": len(results)},
            "metrics": metrics,
            "results": [{k: v for k, v in r.items() if k not in ("stdout", "stderr")} for r in results],
        }
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {out_p}")

    if args.md_out:
        md_p = Path(args.md_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(format_markdown(sysinfo, results, metrics, args.milestone), encoding="utf-8")
        print(f"Wrote Markdown report: {md_p}")

    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
