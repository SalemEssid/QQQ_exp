"""GEMM shape sweep for Qwen2-1.5B projections: FP16 vs INT8, with roofline analysis.

K and N are fixed per layer; only M (tokens in the batch) changes. Each GEMM is
C = A @ W^T with A: M x K activations and W: N x K weights (the nn.Linear layout).
  FP16: torch.mm, FP16 output (cuBLAS, tensor cores, FP32 accumulate).
  INT8: torch._int_mm, int32 output (cuBLASLt). Shapes it rejects are padded with
        zero rows/columns and reported. Padding copies and (de)quantization are not timed.

For every (layer, M, dtype): latency, throughput, arithmetic intensity, theoretical
and empirical roofline ceilings, INT8 speedup over FP16, variance across runs.

Outputs (results/): GEMM_SWEEP.md, gemm_sweep.csv, gemm_sweep_raw.csv, gemm_sweep.json

    python gemm_sweep.py                          # 5 independent runs
    python gemm_sweep.py --repeats 10 --iters 100

The building blocks here (timing, INT8 padding, metrics, report tables) are reused
by gemm_experiments.py.
"""
import argparse
import csv
import datetime
import random
import statistics

import torch

import benchmarks
import hardware_table
from common import RESULTS_DIR, md_table, save_json

LAYERS = [  # name, K, N
    ("QKV projection", 1536, 2048),
    ("Attention output", 1536, 1536),
    ("Gate + Up projection", 1536, 17920),
    ("Down projection", 8960, 1536),
]
M_SWEEP = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
DTYPES = ("fp16", "int8")
ELEM_BYTES = {"fp16": (2, 2), "int8": (1, 4)}  # (A/W element bytes, C element bytes)
UNIT = {"fp16": "TFLOPS", "int8": "TOPS"}
FLUSH_BYTES = 256 * 2**20  # much larger than the A40's 6 MB L2


# ---------------------------------------------------------------- arguments

def add_common_args(ap):
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=5,
                    help="independent runs: fresh tensors, new seed, shuffled shape order")
    ap.add_argument("--iters", type=int, default=50, help="timed iterations per run")
    ap.add_argument("--warmup", type=int, default=10, help="untimed iterations per run")
    ap.add_argument("--int8-pad-m", type=int, default=32,
                    help="M to pad to when M is too small for torch._int_mm (must be > 16)")
    ap.add_argument("--no-flush", action="store_true",
                    help="keep L2 warm between iterations (default: flush L2 before each)")
    ap.add_argument("--peak-bw", type=float, help="theoretical bandwidth GB/s (default: datasheet)")
    ap.add_argument("--peak-fp16", type=float, help="theoretical FP16 TFLOPS (default: datasheet)")
    ap.add_argument("--peak-int8", type=float, help="theoretical INT8 TOPS (default: datasheet)")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def check_args(ap, args):
    if args.int8_pad_m <= 16:
        ap.error("--int8-pad-m must be > 16 (torch._int_mm requires M > 16)")
    return args


# ---------------------------------------------------------------- timing

def time_us(fn, flush, warmup, iters):
    """Per-iteration GPU time of fn() in microseconds, measured with CUDA events.

    All iterations are queued back to back. With flush, a 256 MiB buffer is
    overwritten before each iteration, outside the timed region: this evicts L2,
    so weights are read from DRAM as in real inference, and the GPU is busy while
    the CPU queues the GEMM, so launch latency is not part of the measurement.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(iters)]
    for start, end in events:
        if flush is not None:
            flush.zero_()
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) * 1e3 for s, e in events]


# ---------------------------------------------------------------- INT8 support

def _int8_error(M, K, N):
    """None if torch._int_mm accepts (M x K) @ (K x N), else the error message."""
    if not hasattr(torch, "_int_mm"):
        return "torch._int_mm not available (PyTorch < 2.1)"
    try:
        a = torch.zeros(M, K, dtype=torch.int8, device="cuda")
        w = torch.zeros(N, K, dtype=torch.int8, device="cuda")
        torch._int_mm(a, w.t())
        torch.cuda.synchronize()
        return None
    except RuntimeError as e:
        return str(e).strip().splitlines()[0]


def int8_plan(M, K, N, pad_m):
    """(executed shape or None, status, reason). Probes the real shape first."""
    err = _int8_error(M, K, N)
    if err is None:
        return (M, K, N), "native", ""
    up8 = lambda x: -(-x // 8) * 8  # torch._int_mm needs K and N multiples of 8
    shape = (max(M, pad_m) if M <= 16 else M, up8(K), up8(N))
    if shape != (M, K, N) and _int8_error(*shape) is None:
        return shape, "padded", err
    return None, "unsupported", err


def int8_plans(layers, m_list, pad_m):
    plans = {(l, M): int8_plan(M, K, N, pad_m) for l, K, N in layers for M in m_list}
    for (l, M), (shape, status, reason) in plans.items():
        if status != "native":
            print(f"  INT8 {l}, M={M}: {status} {shape or ''} ({reason})")
    return plans


def exec_shape(plans, layer, K, N, M, dtype):
    """Shape actually run: FP16 always as given, INT8 possibly padded (None = unsupported)."""
    return (M, K, N) if dtype == "fp16" else plans[(layer, M)][0]


# ---------------------------------------------------------------- one GEMM

def make_gemm(dtype, M, K, N, shape):
    """Return (fn, check). Padded rows/columns are zero, so they do not change C."""
    Mx, Kx, Nx = shape
    if dtype == "fp16":
        a = torch.randn(Mx, Kx, device="cuda", dtype=torch.float16)
        w = torch.randn(Nx, Kx, device="cuda", dtype=torch.float16)
        return (lambda: torch.mm(a, w.t())), None
    a = torch.zeros(Mx, Kx, dtype=torch.int8, device="cuda")
    w = torch.zeros(Nx, Kx, dtype=torch.int8, device="cuda")
    a[:M, :K] = torch.randint(-128, 127, (M, K), dtype=torch.int8, device="cuda")
    w[:N, :K] = torch.randint(-128, 127, (N, K), dtype=torch.int8, device="cuda")
    fn = lambda: torch._int_mm(a, w.t())

    def check():
        rows = min(M, 64)
        out = fn()[:rows, :N]
        ref = (a[:rows].double() @ w[:N].double().t()).to(torch.int32)  # exact: |sum| < 2^53
        return bool(torch.equal(out, ref))

    return fn, check


# ---------------------------------------------------------------- ceilings

def theoretical_peaks(name, args):
    ds, _ = hardware_table.datasheet(name)
    peaks = {"bw": args.peak_bw or ds["bw"], "fp16": args.peak_fp16 or ds["fp16"],
             "int8": args.peak_int8 or ds["int8"]}
    missing = [k for k, v in peaks.items() if v is None]
    if missing:
        raise SystemExit(f"No datasheet peak for {name}: pass " +
                         " ".join(f"--peak-{k}" for k in missing))
    return peaks


def empirical_ceilings():
    """Best measured D2D-copy bandwidth and square-GEMM throughput on this GPU, now."""
    bw = [r["GB/s"] for r in benchmarks.bench_bandwidth([256, 1024]) if r["test"] == "D2D copy"]
    fp16 = [r["TFLOPS"] for r in benchmarks.bench_fp16([4096, 8192, 16384])]
    int8 = [r["TOPS"] for r in benchmarks.bench_int8([4096, 8192, 16384]) if r.get("TOPS")]
    return {"bw": max(bw), "fp16": max(fp16), "int8": max(int8) if int8 else None}


def ridge(peaks, dtype):
    """Arithmetic intensity (FLOP/B) where the roofline turns from memory- to compute-bound."""
    return peaks[dtype] / peaks["bw"] * 1e3


# ---------------------------------------------------------------- sweep

def setup(args, ceilings=True):
    """CUDA check, roofline ceilings (unless ceilings=False), L2 flush buffer, run metadata."""
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available: run env_report.py to see why.")
    torch.cuda.set_device(args.gpu)
    gpu = torch.cuda.get_device_name(args.gpu)
    theo = emp = None
    if ceilings:
        theo = theoretical_peaks(gpu, args)
        print("measuring empirical ceilings ...")
        emp = empirical_ceilings()
        print(f"  bandwidth {emp['bw']:.1f} GB/s, FP16 {emp['fp16']:.1f} TFLOPS, "
              f"INT8 {num(emp['int8'])} TOPS")
    flush = None if args.no_flush else torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    meta = {"time": f"{datetime.datetime.now():%Y-%m-%d %H:%M}", "gpu": gpu,
            "torch": torch.__version__, "cuda": torch.version.cuda, "repeats": args.repeats,
            "iters": args.iters, "warmup": args.warmup, "flush": "no" if args.no_flush else "yes",
            "int8_pad_m": getattr(args, "int8_pad_m", None), "seed": args.seed}
    return meta, theo, emp, flush


def run_sweep(layers, m_list, plans, args, flush):
    """Time every (layer, M, dtype) in args.repeats independent runs.

    Each run re-creates tensors with a new seed and visits shapes in a new random
    order; FP16 and INT8 of one shape run back to back, order alternating per run.
    Returns ({(layer, M, dtype): [median us of each run]}, raw rows, INT8 checks).
    """
    shapes = [(l, K, N, M) for l, K, N in layers for M in m_list]
    run_medians, raw, checks = {}, [], {}
    for run in range(args.repeats):
        torch.manual_seed(args.seed + run)
        order = shapes[:]
        random.Random(args.seed + run).shuffle(order)
        dtypes = DTYPES if run % 2 == 0 else DTYPES[::-1]
        for layer, K, N, M in order:
            for dtype in dtypes:
                shape = exec_shape(plans, layer, K, N, M, dtype)
                if shape is None:
                    continue
                fn, check = make_gemm(dtype, M, K, N, shape)
                if check is not None and (layer, M) not in checks:
                    checks[(layer, M)] = check()
                times = time_us(fn, flush, args.warmup, args.iters)
                run_medians.setdefault((layer, M, dtype), []).append(statistics.median(times))
                raw += [{"run": run, "layer": layer, "K": K, "N": N, "M": M, "dtype": dtype,
                         "M_exec": shape[0], "iter": i, "latency_us": t}
                        for i, t in enumerate(times)]
        print(f"run {run + 1}/{args.repeats} done")
    return run_medians, raw, checks


def summarise(layer, K, N, M, dtype, shape, status, run_medians, theo, emp):
    Mx, Kx, Nx = shape
    in_b, out_b = ELEM_BYTES[dtype]
    flops_exec = 2 * Mx * Kx * Nx
    # Minimum DRAM traffic: each operand moved once.
    bytes_act, bytes_weight, bytes_out = in_b * Mx * Kx, in_b * Nx * Kx, out_b * Mx * Nx
    bytes_total = bytes_act + bytes_weight + bytes_out
    ai = flops_exec / bytes_total
    mean = statistics.mean(run_medians)
    std = statistics.stdev(run_medians) if len(run_medians) > 1 else 0.0
    t = mean * 1e-6
    exec_thr = flops_exec / t / 1e12
    theo_ceil = min(theo[dtype], ai * theo["bw"] / 1e3)  # GB/s x FLOP/B = GFLOP/s
    emp_ceil = min(emp[dtype], ai * emp["bw"] / 1e3) if emp[dtype] else None
    return {
        "layer": layer, "K": K, "N": N, "M": M, "dtype": dtype,
        "M_exec": Mx, "K_exec": Kx, "N_exec": Nx,
        "int8_status": status if dtype == "int8" else "",
        "runs": len(run_medians),
        "latency_us_mean": mean, "latency_us_std": std,
        "latency_cv_pct": 100 * std / mean,
        "latency_us_min": min(run_medians), "latency_us_max": max(run_medians),
        "throughput_useful": 2 * M * K * N / t / 1e12,  # real M only; TFLOPS or TOPS
        "throughput_exec": exec_thr,                     # includes padded rows
        "bytes_act": bytes_act, "bytes_weight": bytes_weight, "bytes_out": bytes_out,
        "bytes_total": bytes_total,
        "arith_intensity": ai,
        "ceiling_theoretical": theo_ceil,
        "ceiling_empirical": emp_ceil,
        "pct_of_theoretical": 100 * exec_thr / theo_ceil,
        "pct_of_empirical": 100 * exec_thr / emp_ceil if emp_ceil else None,
        "bound": "memory" if ai < ridge(theo, dtype) else "compute",
    }


def summarise_all(layers, m_list, plans, run_medians, theo, emp):
    rows = []
    for layer, K, N in layers:
        for M in m_list:
            for dtype in DTYPES:
                meds = run_medians.get((layer, M, dtype))
                if meds:
                    rows.append(summarise(layer, K, N, M, dtype,
                                          exec_shape(plans, layer, K, N, M, dtype),
                                          plans[(layer, M)][1], meds, theo, emp))
    return rows


def paired_stats(num_runs, den_runs):
    """Mean and std over runs of num[r] / den[r] (both measured in the same run)."""
    s = [a / b for a, b in zip(num_runs, den_runs)]
    return statistics.mean(s), (statistics.stdev(s) if len(s) > 1 else 0.0)


def int8_speedups(layers, m_list, run_medians):
    out = {}
    for layer, _, _ in layers:
        for M in m_list:
            f16, i8 = run_medians.get((layer, M, "fp16")), run_medians.get((layer, M, "int8"))
            if f16 and i8:
                out[(layer, M)] = paired_stats(f16, i8)
    return out


# ---------------------------------------------------------------- report pieces

def num(x, nd=1):
    return "n/a" if x is None else f"{x:,.{nd}f}"


def pm(mean, std, nd=1):
    return f"{mean:.{nd}f} ± {std:.{nd}f}"


def index_rows(rows):
    return {(r["layer"], r["M"], r["dtype"]): r for r in rows}


def header(title, meta):
    return [f"# {title}\n",
            f"Generated {meta['time']} on **{meta['gpu']}**, PyTorch {meta['torch']} "
            f"(CUDA {meta['cuda']}). {meta['repeats']} independent runs x {meta['iters']} timed "
            f"iterations ({meta['warmup']} warm-up), L2 flushed before each iteration: "
            f"**{meta['flush']}**.\n"]


def ceilings_section(theo, emp):
    return [
        "## Roofline ceilings\n",
        md_table(["", "Theoretical (datasheet)", "Empirical (measured)"], [
            ["Memory bandwidth (GB/s)", num(theo["bw"]), num(emp["bw"])],
            ["FP16 peak (TFLOPS)", num(theo["fp16"]), num(emp["fp16"])],
            ["INT8 peak (TOPS)", num(theo["int8"]), num(emp["int8"])],
            ["FP16 ridge point (FLOP/B)", num(ridge(theo, "fp16"), 0), num(ridge(emp, "fp16"), 0)],
            ["INT8 ridge point (OP/B)", num(ridge(theo, "int8"), 0),
             num(ridge(emp, "int8"), 0) if emp["int8"] else "n/a"],
        ]),
        "\nEmpirical: best D2D copy bandwidth and best square GEMM (N = 4096-16384), "
        "measured at the start of this run.\n",
    ]


def padding_section(plans):
    out = ["## INT8 shape support and padding\n"]
    special = [(l, M, p) for (l, M), p in plans.items() if p[1] != "native"]
    if not special:
        return out + ["All INT8 shapes ran natively (no padding).\n"]
    out.append(md_table(["Layer", "M", "Status", "Executed shape (M x K x N)", "Reason"], [
        [l, M, p[1], "x".join(map(str, p[0])) if p[0] else "-", p[2]] for l, M, p in special]))
    out.append("\nPadded INT8 runs compute zero rows that are thrown away: their latency "
               "is the latency of the padded GEMM, and throughput counts only the real M rows.\n")
    return out


def metrics_table(by_key, layer, dtype, m_list, checks, extra_headers=(), extra=None):
    """One row per M. extra(layer, M, dtype) -> list of cells for extra_headers."""
    unit, is8 = UNIT[dtype], dtype == "int8"
    headers = (["M"] + (["Executed M"] if is8 else []) +
               ["Latency us (mean ± std)", "CV %", unit, "AI (FLOP/B)",
                f"Theoretical ceiling ({unit})", f"Empirical ceiling ({unit})",
                "% of empirical", "Bound"] + (["Correct"] if is8 else []) + list(extra_headers))
    table = []
    for M in m_list:
        r = by_key.get((layer, M, dtype))
        if r is None:
            table.append([M, "unsupported"] + ["-"] * (len(headers) - 2))
            continue
        row = [M] + ([r["M_exec"]] if is8 else []) + [
            pm(r["latency_us_mean"], r["latency_us_std"]), num(r["latency_cv_pct"]),
            num(r["throughput_useful"], 2), num(r["arith_intensity"]),
            num(r["ceiling_theoretical"]), num(r["ceiling_empirical"]),
            num(r["pct_of_empirical"], 0), r["bound"]]
        if is8:
            ok = checks.get((layer, M))
            row.append("n/a" if ok is None else ("pass" if ok else "FAIL"))
        if extra:
            row += extra(layer, M, dtype)
        table.append(row)
    return md_table(headers, table)


def speedup_section(layers, m_list, speedups):
    return ["## INT8 speedup over FP16\n",
            "FP16 latency / INT8 latency, computed per run, mean ± std across runs.\n",
            md_table(["M"] + [l for l, _, _ in layers], [
                [M] + [pm(*speedups[(l, M)], nd=2) if (l, M) in speedups else "n/a"
                       for l, _, _ in layers] for M in m_list]),
            ""]


def method_section(extra_notes=()):
    return ["## Method\n",
            "- GEMM: C[M x N] = A[M x K] @ W^T with W stored N x K (nn.Linear layout), random data. "
            "FP16 via `torch.mm` (cuBLAS, FP32 accumulate); INT8 via `torch._int_mm` "
            "(cuBLASLt, int32 accumulate and output).",
            "- Timing: CUDA events. Per run: warm-up, then timed iterations queued back to back; "
            "a 256 MiB buffer is overwritten before each iteration (outside the timed region) "
            "so weights come from DRAM, not L2. Run latency = median over iterations.",
            "- Independent runs: each run re-creates all tensors with a new seed and visits shapes "
            "in a new random order; FP16 and INT8 of one shape run back to back, order alternating "
            "between runs. Reported latency = mean ± std of the run medians; CV = std / mean.",
            "- Throughput = 2·M·K·N / latency, counting real M only.",
            "- Arithmetic intensity (AI) = FLOPs / minimum DRAM bytes, each operand moved once: "
            "activations M·K and weights N·K read, outputs M·N written. FP16 uses 2 B per element "
            "everywhere; INT8 reads 1 B and writes 4 B (int32). "
            "For padded INT8 runs, AI and % of ceiling use the executed (padded) shape.",
            "- Theoretical ceiling = min(datasheet peak, AI x datasheet bandwidth). "
            "Empirical ceiling = min(measured peak, AI x measured bandwidth).",
            "- Not timed: activation quantization, output dequantization, padding copies.",
            "- INT8 correctness: first min(M, 64) output rows compared with an exact float64 "
            "reference, once per shape."] + list(extra_notes)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_outputs(stem, meta, theo, emp, plans, rows, raw, checks, speedups, extra=None):
    """results/<stem>.csv (summary), <stem>_raw.csv (every iteration), <stem>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(RESULTS_DIR / f"{stem}.csv", rows)
    write_csv(RESULTS_DIR / f"{stem}_raw.csv", raw)
    save_json(f"{stem}.json", {
        "meta": meta, "theoretical": theo, "empirical": emp,
        "int8_plans": [{"layer": l, "M": M, "status": p[1], "executed_shape": p[0], "reason": p[2]}
                       for (l, M), p in plans.items()],
        "int8_checks": [{"layer": l, "M": M, "ok": ok} for (l, M), ok in checks.items()],
        "speedups": [{"layer": l, "M": M, "mean": s[0], "std": s[1]}
                     for (l, M), s in speedups.items()],
        "rows": rows, **(extra or {})})


def write_report(name, text):
    path = RESULTS_DIR / name
    path.write_text(text, encoding="utf-8")
    print(f"done -> {path}")
    return path


# ---------------------------------------------------------------- this experiment

def to_markdown(meta, theo, emp, plans, rows, speedups, checks):
    by_key = index_rows(rows)
    out = header("GEMM sweep: Qwen2-1.5B projections, FP16 vs INT8", meta)
    out += ceilings_section(theo, emp) + padding_section(plans)
    for layer, K, N in LAYERS:
        out.append(f"## {layer} (K = {K:,}, N = {N:,})\n")
        for dtype in DTYPES:
            out += [f"### {dtype.upper()}\n", metrics_table(by_key, layer, dtype, M_SWEEP, checks), ""]
    out += speedup_section(LAYERS, M_SWEEP, speedups) + method_section()
    return "\n".join(out) + "\n"


def main():
    ap = add_common_args(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    args = check_args(ap, ap.parse_args())
    meta, theo, emp, flush = setup(args)
    plans = int8_plans(LAYERS, M_SWEEP, args.int8_pad_m)
    run_medians, raw, checks = run_sweep(LAYERS, M_SWEEP, plans, args, flush)
    rows = summarise_all(LAYERS, M_SWEEP, plans, run_medians, theo, emp)
    speedups = int8_speedups(LAYERS, M_SWEEP, run_medians)
    save_outputs("gemm_sweep", meta, theo, emp, plans, rows, raw, checks, speedups)
    write_report("GEMM_SWEEP.md", to_markdown(meta, theo, emp, plans, rows, speedups, checks))


if __name__ == "__main__":
    main()
