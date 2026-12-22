"""Experiment 3: padding M to 128 vs native GEMM (QKV projection by default).

For each M in {40, 48, 56, 64, 72, 80, 96, 112} (padded M = 128), FP16 and INT8:
  1   native               C = A @ W^T on the real M x K input
  2   padded, pre-padded   same GEMM on a preallocated 128 x K input whose extra rows
                           are zero; output is 128 x N
  3   padded, end-to-end   F.pad(A) to 128 rows (allocate, zero-fill, copy) + GEMM +
                           copy the first M output rows into a new M x N tensor
  4x  native with an alternative kernel selection, where this PyTorch build allows it:
      4a  cuBLASLt backend        preferred_blas_library("cublaslt")              FP16
      4b  no reduced-precision    allow_fp16_reduced_precision_reduction = False  FP16
          reduction (cuBLAS math mode; changes split-K choices)
      4c  addmm with zero bias    cuBLASLt bias-epilogue path                     FP16
      4d  swapped operands        (W @ A^T)^T: cuBLAS sees an N x M problem;      FP16, INT8
                                  result is a transposed view (no copy)
      4e  torch.compile           mode max-autotune-no-cudagraphs: Triton         FP16
                                  templates vs cuBLAS, autotuned (--compile, slow)
  Each alternative is profiled; the report says whether it really ran a different kernel.

Correctness, once per shape before timing:
  FP16: vs a float64 reference of the same inputs, elementwise
        |C - ref| <= 8 * eps16 * (|ref| + sqrt(K) * rms(A) * rms(W)),  eps16 = 2^-10.
        sqrt(K) * rms(A) * rms(W) is the typical size of an output element; the factor 8
        covers FP16 rounding of split-K partial sums (see TOL_FACTOR).
  INT8: exact match.
  Padded outputs must have exactly zero extra rows. Every config is also compared
  with native (max difference, bitwise equality).

Outputs (results/): EXP3_PADDING.md, exp3_padding.csv, exp3_padding_raw.csv,
exp3_padding.json, exp3_kernel_list.csv, traces/exp3_*.json

    python gemm_padding.py
    python gemm_padding.py --compile                  # also try torch.compile max-autotune
    python gemm_padding.py --layer "Down projection"  # another Qwen2-1.5B layer
"""
import argparse
import contextlib
import math
import random
import statistics

import torch
import torch.nn.functional as F

import gemm_experiments as gx
import gemm_sweep as gs
from common import RESULTS_DIR, md_table, save_json

DEFAULT_M = [40, 48, 56, 64, 72, 80, 96, 112]
EPS16 = 2.0 ** -10  # FP16 machine epsilon
# cuBLAS may add split-K partial sums in FP16 (PyTorch allows it by default). Simulated
# worst case at K = 1536: 0.4 x eps16 with FP32 accumulation, 3.1 x with 16 FP16-reduced
# splits. 8 x leaves ~2.6x margin; real bugs (errors ~ output scale) exceed it ~60x.
TOL_FACTOR = 8
CONFIGS = [  # id, description, dtypes it applies to
    ("1", "native", ("fp16", "int8")),
    ("2", "padded, pre-padded input", ("fp16", "int8")),
    ("3", "padded, incl. input prep + output copy", ("fp16", "int8")),
    ("4a", "native, cuBLASLt backend", ("fp16",)),
    ("4b", "native, no FP16 reduced-precision reduction", ("fp16",)),
    ("4c", "native, addmm with zero bias (cuBLASLt epilogue)", ("fp16",)),
    ("4d", "native, swapped operands (W @ A^T)^T", ("fp16", "int8")),
    ("4e", "native, torch.compile max-autotune", ("fp16",)),
]
DESC = {c: d for c, d, _ in CONFIGS}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", default="QKV projection", choices=[l for l, _, _ in gs.LAYERS])
    ap.add_argument("--m", type=int, nargs="+", default=DEFAULT_M, help="original M values")
    ap.add_argument("--pad-to", type=int, default=128, help="padded M")
    ap.add_argument("--dtypes", nargs="+", default=list(gs.DTYPES), choices=gs.DTYPES)
    ap.add_argument("--compile", action="store_true", help="add config 4e (torch.compile)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=5, help="independent runs")
    ap.add_argument("--iters", type=int, default=50, help="timed iterations per run")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--profile-calls", type=int, default=20)
    ap.add_argument("--no-flush", action="store_true", help="keep L2 warm between iterations")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if any(M > args.pad_to for M in args.m):
        ap.error("every M must be <= --pad-to")
    return args


# ---------------------------------------------------------------- configurations

@contextlib.contextmanager
def blas_backend(name):
    prev = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library(name)
    try:
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(prev)


@contextlib.contextmanager
def fp16_reduced_precision(allowed):
    m = torch.backends.cuda.matmul
    prev = m.allow_fp16_reduced_precision_reduction
    m.allow_fp16_reduced_precision_reduction = allowed
    try:
        yield
    finally:
        m.allow_fp16_reduced_precision_reduction = prev


_COMPILED = None


def compiled_mm():
    global _COMPILED
    if _COMPILED is None:
        torch._dynamo.config.cache_size_limit = 64  # one graph per M; avoid eager fallback
        _COMPILED = torch.compile(lambda a, w: torch.mm(a, w.t()),
                                  mode="max-autotune-no-cudagraphs", dynamic=False)
    return _COMPILED


class Case:
    """Inputs for one (dtype, M): A (M x K), W (N x K), zero-padded copy of A (Mp x K)."""

    def __init__(self, dtype, M, Mp, K, N):
        self.dtype, self.M, self.Mp, self.K, self.N = dtype, M, Mp, K, N
        if dtype == "fp16":
            self.a = torch.randn(M, K, device="cuda", dtype=torch.float16)
            self.w = torch.randn(N, K, device="cuda", dtype=torch.float16)
            self.bias = torch.zeros(N, device="cuda", dtype=torch.float16)
        else:
            self.a = torch.randint(-128, 127, (M, K), dtype=torch.int8, device="cuda")
            self.w = torch.randint(-128, 127, (N, K), dtype=torch.int8, device="cuda")
        self.a_pad = torch.zeros(Mp, K, dtype=self.a.dtype, device="cuda")
        self.a_pad[:M] = self.a


def configs_for(dtype, args):
    return [c for c, _, dts in CONFIGS if dtype in dts and (c != "4e" or args.compile)]


def config_fn(case, cid):
    """(fn, context factory) for one configuration on one case."""
    mm = torch.mm if case.dtype == "fp16" else torch._int_mm
    a, w, M, Mp = case.a, case.w, case.M, case.Mp
    none = contextlib.nullcontext
    native = lambda: mm(a, w.t())
    if cid == "1":
        return native, none
    if cid == "2":
        a_pad = case.a_pad
        return (lambda: mm(a_pad, w.t())), none
    if cid == "3":
        return (lambda: mm(F.pad(a, (0, 0, 0, Mp - M)), w.t())[:M].clone()), none
    if cid == "4a":
        return native, lambda: blas_backend("cublaslt")
    if cid == "4b":
        return native, lambda: fp16_reduced_precision(False)
    if cid == "4c":
        bias = case.bias
        return (lambda: torch.addmm(bias, a, w.t())), none
    if cid == "4d":
        return (lambda: mm(w, a.t()).t()), none
    if cid == "4e":
        f = compiled_mm()
        return (lambda: f(a, w)), none
    raise ValueError(cid)


def short_err(e):
    lines = str(e).strip().splitlines()
    return f"{type(e).__name__}: {lines[0][:160] if lines else ''}"


# ---------------------------------------------------------------- correctness

def rms(t):
    return t.double().pow(2).mean().sqrt().item()


def check(case, out, ref, native_valid):
    M = case.M
    valid = out[:M]
    err = (valid.double() - ref).abs()
    r = {"pad_rows_zero": bool((out[M:] == 0).all()) if out.shape[0] > M else None,
         "max_abs_err": err.max().item(), "max_err_over_tol": None, "exact": None}
    if case.dtype == "int8":
        r["exact"] = bool(torch.equal(valid, ref.to(torch.int32)))
        ok = r["exact"]
    else:
        scale = math.sqrt(case.K) * rms(case.a) * rms(case.w)  # typical |output element|
        tol = TOL_FACTOR * EPS16 * (ref.abs() + scale)
        r["max_err_over_tol"] = (err / tol).max().item()
        ok = r["max_err_over_tol"] <= 1.0
    if native_valid is None:  # native itself failed for this shape
        r["max_abs_diff_vs_native"] = r["bitwise_equal_native"] = None
    else:
        r["max_abs_diff_vs_native"] = (valid.double() - native_valid.double()).abs().max().item()
        r["bitwise_equal_native"] = bool(torch.equal(valid, native_valid))
    r["pass"] = ok and r["pad_rows_zero"] is not False
    return r


def correctness_pass(K, N, args):
    """Run every config once per shape; return checks and the configs that failed to run."""
    torch.manual_seed(args.seed)
    checks, unavailable = {}, {}
    for dtype in args.dtypes:
        for M in args.m:
            case = Case(dtype, M, args.pad_to, K, N)
            ref = case.a.double() @ case.w.double().t()
            native_valid = None
            for cid in configs_for(dtype, args):  # "1" (native) comes first
                try:
                    fn, ctx = config_fn(case, cid)
                    with ctx():
                        out = fn()
                    torch.cuda.synchronize()
                except Exception as e:  # config not accessible in this build / shape
                    unavailable[(dtype, M, cid)] = short_err(e)
                    print(f"  {dtype} M={M} config {cid}: unavailable ({short_err(e)})")
                    continue
                if cid == "1":
                    native_valid = out[:M]
                checks[(dtype, M, cid)] = check(case, out, ref, native_valid)
    return checks, unavailable


# ---------------------------------------------------------------- timing & profiling

def timing_pass(K, N, args, flush, available):
    """Independent runs: fresh inputs per run, shuffled shapes, rotated config order."""
    run_medians, raw = {}, []
    shapes = [(dt, M) for dt in args.dtypes for M in args.m]
    for run in range(args.repeats):
        torch.manual_seed(args.seed + run)
        order = shapes[:]
        random.Random(args.seed + run).shuffle(order)
        for dtype, M in order:
            case = Case(dtype, M, args.pad_to, K, N)
            cids = [c for c in configs_for(dtype, args) if (dtype, M, c) in available]
            if not cids:
                continue
            k = run % len(cids)
            for cid in cids[k:] + cids[:k]:
                fn, ctx = config_fn(case, cid)
                with ctx():
                    times = gs.time_us(fn, flush, args.warmup, args.iters)
                run_medians.setdefault((dtype, M, cid), []).append(statistics.median(times))
                raw += [{"run": run, "dtype": dtype, "M": M, "M_padded": args.pad_to,
                         "config": cid, "iter": i, "latency_us": t} for i, t in enumerate(times)]
        print(f"run {run + 1}/{args.repeats} done")
    return run_medians, raw


def profiling_pass(K, N, args, flush, available):
    gx.TRACE_DIR.mkdir(parents=True, exist_ok=True)
    exclude = frozenset()
    if flush is not None:
        exclude = frozenset(e["name"] for e in gx.profile_calls(
            lambda: None, flush, 3, gx.TRACE_DIR / "exp3_flush_only.json"))
    torch.manual_seed(args.seed)
    profiles = {}
    for dtype in args.dtypes:
        for M in args.m:
            case = Case(dtype, M, args.pad_to, K, N)
            for cid in configs_for(dtype, args):
                if (dtype, M, cid) not in available:
                    continue
                fn, ctx = config_fn(case, cid)
                with ctx():
                    events = gx.profile_calls(fn, flush, args.profile_calls,
                                              gx.TRACE_DIR / f"exp3_{dtype}_M{M}_cfg{cid}.json",
                                              exclude)
                profiles[(dtype, M, cid)] = gx.kernel_summary(events, args.profile_calls)
    return profiles


# ---------------------------------------------------------------- results

def kernel_ids(profiles):
    ids = {}
    for key in sorted(profiles, key=lambda k: (gs.DTYPES.index(k[0]), k[1], k[2])):
        for k in profiles[key]["kernels"]:
            ids.setdefault(k["name"], f"K{len(ids) + 1}")
    return ids


def build_rows(K, N, args, run_medians, checks, profiles, ids):
    rows = []
    for dtype in args.dtypes:
        for M in args.m:
            native = run_medians.get((dtype, M, "1"))
            native_k = {k["name"] for k in profiles.get((dtype, M, "1"), {}).get("kernels", [])}
            for cid in configs_for(dtype, args):
                meds = run_medians.get((dtype, M, cid))
                if not meds:
                    continue
                mean = statistics.mean(meds)
                std = statistics.stdev(meds) if len(meds) > 1 else 0.0
                t = mean * 1e-6
                Mx = args.pad_to if cid in ("2", "3") else M
                ratio = gs.paired_stats(meds, native) if native else (None, None)
                p = profiles.get((dtype, M, cid))
                names = [k["name"] for k in p["kernels"]] if p else []
                rows.append({
                    "dtype": dtype, "M": M, "M_exec": Mx, "config": cid, "description": DESC[cid],
                    "runs": len(meds), "latency_us_mean": mean, "latency_us_std": std,
                    "latency_cv_pct": 100 * std / mean,
                    "latency_us_min": min(meds), "latency_us_max": max(meds),
                    "throughput_useful": 2 * M * K * N / t / 1e12,
                    "throughput_exec": 2 * Mx * K * N / t / 1e12,
                    "vs_native_mean": ratio[0], "vs_native_std": ratio[1],
                    "kernels": " + ".join(ids[n] for n in names),
                    "kernel_names": " | ".join(names),
                    "launches_per_call": p["launches_per_call"] if p else None,
                    "kernel_time_us_per_call": p["gpu_time_us_per_call"] if p else None,
                    "different_kernel_from_native": (set(names) != native_k) if p and native_k
                    else None,
                    **{f"check_{k}": v for k, v in checks.get((dtype, M, cid), {}).items()},
                })
    return rows


def yn(x):
    return "n/a" if x is None else ("yes" if x else "no")


def g3(x):
    return "n/a" if x is None else f"{x:.3g}"


def to_markdown(meta, layer, K, N, args, rows, unavailable, profiles, ids):
    by = {(r["dtype"], r["M"], r["config"]): r for r in rows}
    out = gs.header(f"Experiment 3: padding M to {args.pad_to}, {layer} "
                    f"(K = {K:,}, N = {N:,})", meta)

    # Configurations and availability
    cfg_rows = []
    for cid, desc, dts in CONFIGS:
        if cid == "4e" and not args.compile:
            cfg_rows.append([cid, desc, "/".join(dts), "not run (use --compile)"])
            continue
        status = []
        for dt in dts:
            if dt not in args.dtypes:
                continue
            bad = [M for M in args.m if (dt, M, cid) in unavailable]
            status.append(f"{dt}: " + ("yes" if not bad else
                                       f"no at M = {', '.join(map(str, bad))}"))
        cfg_rows.append([cid, desc, "/".join(dts), "; ".join(status)])
    out += ["## Configurations\n",
            md_table(["ID", "Configuration", "Dtypes", "Accessible"], cfg_rows), ""]

    # Summary: latency relative to native
    for dtype in args.dtypes:
        cids = configs_for(dtype, args)
        table = []
        for M in args.m:
            row = [M]
            for cid in cids:
                r = by.get((dtype, M, cid))
                if r is None:
                    row.append("n/a")
                elif cid == "1":
                    row.append(f"{gs.pm(r['latency_us_mean'], r['latency_us_std'])} us")
                else:
                    row.append(gs.pm(r["vs_native_mean"], r["vs_native_std"], nd=3))
            table.append(row)
        out += [f"## {dtype.upper()} summary: latency relative to native\n",
                "Native column in microseconds; other columns = config latency / native latency, "
                "computed per run, mean ± std (below 1 = faster than native).\n",
                md_table(["M"] + [f"{c} {DESC[c]}" for c in cids], table), ""]

    # Details
    for dtype in args.dtypes:
        unit = gs.UNIT[dtype]
        table = []
        for M in args.m:
            for cid in configs_for(dtype, args):
                r = by.get((dtype, M, cid))
                if r is None:
                    table.append([M, cid, "unavailable"] + ["-"] * 9)
                    continue
                table.append([M, cid, r["M_exec"], gs.pm(r["latency_us_mean"], r["latency_us_std"]),
                              gs.num(r["latency_cv_pct"]), gs.num(r["throughput_useful"], 2),
                              gs.num(r["throughput_exec"], 2),
                              gs.pm(r["vs_native_mean"], r["vs_native_std"], nd=3),
                              r["kernels"] or "n/a", gs.num(r["launches_per_call"], 0),
                              gs.num(r["kernel_time_us_per_call"]),
                              yn(r["different_kernel_from_native"]) if cid != "1" else "-"])
        out += [f"## {dtype.upper()} details\n",
                md_table(["M", "Config", "Executed M", "Latency us (mean ± std)", "CV %",
                          f"{unit} (useful)", f"{unit} (executed)", "vs native", "Kernels",
                          "Launches/call", "Kernel time/call (us)", "Different kernel"], table),
                "\nUseful throughput counts the real M rows; executed throughput counts the "
                "padded rows too.\n"]

    # Correctness
    for dtype in args.dtypes:
        table = []
        for M in args.m:
            for cid in configs_for(dtype, args):
                r = by.get((dtype, M, cid))
                if r is None or "check_pass" not in r:
                    continue
                crit = (gs.num(r["check_max_err_over_tol"], 3) if dtype == "fp16"
                        else yn(r["check_exact"]))
                table.append([M, cid, g3(r["check_max_abs_err"]), crit,
                              g3(r["check_max_abs_diff_vs_native"]),
                              yn(r["check_bitwise_equal_native"]), yn(r["check_pad_rows_zero"]),
                              "pass" if r["check_pass"] else "FAIL"])
        crit_h = "max err / tol (pass ≤ 1)" if dtype == "fp16" else "exact"
        out += [f"## {dtype.upper()} correctness\n",
                md_table(["M", "Config", "max abs err vs FP64", crit_h, "max abs diff vs native",
                          "bitwise = native", "padded rows zero", "Result"], table), ""]

    if unavailable:
        out += ["## Unavailable configurations\n",
                md_table(["Dtype", "M", "Config", "Error"],
                         [[dt, M, c, e] for (dt, M, c), e in sorted(unavailable.items())]), ""]

    if profiles:
        uses = {}
        for (dt, M, cid), p in profiles.items():
            for k in p["kernels"]:
                uses.setdefault(k["name"], set()).add(cid)
        out += ["## Kernel legend\n",
                md_table(["ID", "Kernel", "Used by configs"],
                         [[ids[n], f"`{n}`", ", ".join(sorted(uses[n]))]
                          for n in sorted(ids, key=lambda n: int(ids[n][1:]))]), ""]

    out += ["## Method\n",
            f"- Shapes: {layer}, K = {K}, N = {N}; M in {args.m}, padded to {args.pad_to}. "
            "W stored N x K (nn.Linear layout). FP16 via `torch.mm`, INT8 via `torch._int_mm`.",
            "- Timing: CUDA events, L2 flushed before every iteration (outside the timed region). "
            "Run latency = median of the iterations; reported = mean ± std over independent runs "
            "(fresh inputs and new seed per run, shapes shuffled, config order rotated).",
            "- Config 2 times only the GEMM on an input padded in advance. Config 3 times "
            "`F.pad` (allocate 128 x K, zero-fill, copy M rows) + GEMM + copying the M valid rows "
            "to a new tensor, i.e. what padding costs when done per call.",
            "- Config 4d returns a transposed view; making it row-major would add a copy.",
            f"- FP16 correctness: elementwise |C - ref| ≤ {TOL_FACTOR} x eps16 x (|ref| + sqrt(K) x "
            "rms(A) x rms(W)) against a float64 reference of the same FP16 inputs, eps16 = 2^-10 "
            "(FP16 machine epsilon). sqrt(K) x rms(A) x rms(W) is the typical size of an output "
            "element, so near-zero outputs get an absolute allowance. The factor covers cuBLAS "
            "adding split-K partial sums in FP16 (allowed by PyTorch by default): a CPU "
            "simulation at K = 1536 gave at most 0.4 x eps16 with FP32 accumulation and 3.1 x "
            "with 16 FP16-reduced splits. Indexing or padding bugs give errors on the order of the "
            "output scale, about 60x over the tolerance. "
            "INT8 must match exactly. Padded configs must give exactly zero extra rows.",
            f"- Kernels: {args.profile_calls} calls per config under torch.profiler; flush kernel "
            "removed. Different kernel = the set of kernel names differs from native at the same M. "
            "Traces in `results/traces/exp3_*.json`."]
    return "\n".join(out) + "\n"


def main():
    args = parse_args()
    layer, K, N = next(x for x in gs.LAYERS if x[0] == args.layer)
    meta, _, _, flush = gs.setup(args, ceilings=False)
    meta.update({"layer": layer, "M": args.m, "pad_to": args.pad_to, "compile": args.compile})
    print("correctness ...")
    checks, unavailable = correctness_pass(K, N, args)
    available = set(checks)
    print("timing ...")
    run_medians, raw = timing_pass(K, N, args, flush, available)
    print("profiling kernels ...")
    profiles = profiling_pass(K, N, args, flush, available)
    ids = kernel_ids(profiles)
    rows = build_rows(K, N, args, run_medians, checks, profiles, ids)

    RESULTS_DIR.mkdir(exist_ok=True)
    gs.write_csv(RESULTS_DIR / "exp3_padding.csv", rows)
    gs.write_csv(RESULTS_DIR / "exp3_padding_raw.csv", raw)
    klist = [{"dtype": dt, "M": M, "config": cid, "kernel_id": ids[k["name"]],
              "kernel": k["name"], "type": k["cat"], "grid": gx.dims(k["grid"]),
              "block": gx.dims(k["block"]), "launches_per_call": k["launches_per_call"],
              "dur_us_mean": k["dur_us_mean"], "dur_us_std": k["dur_us_std"]}
             for (dt, M, cid), p in profiles.items() for k in p["kernels"]]
    gs.write_csv(RESULTS_DIR / "exp3_kernel_list.csv", klist)
    save_json("exp3_padding.json", {
        "meta": meta, "rows": rows, "kernels": klist,
        "unavailable": [{"dtype": dt, "M": M, "config": c, "error": e}
                        for (dt, M, c), e in unavailable.items()]})
    gs.write_report("EXP3_PADDING.md",
                    to_markdown(meta, layer, K, N, args, rows, unavailable, profiles, ids))


if __name__ == "__main__":
    main()
