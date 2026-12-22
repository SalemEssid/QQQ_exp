"""Follow-up GEMM experiments on Qwen2-1.5B shapes (same method as gemm_sweep.py).

  reverse  Experiment 1: Down projection A (K=8960, N=1536) vs reversed B (K=1536, N=8960).
           Same weights and FLOPs per M; reduction and output dimensions swap, so
           activation and output traffic differ. M = 32 ... 2048.
  kernels  Experiment 2: dense M sweep (32 ... 128) on the QKV projection, plus the CUDA
           kernels each GEMM launches, from torch.profiler: kernel name, duration,
           grid and block dimensions, launches per call.

Outputs (results/):
  reverse  EXP1_REVERSE.md, exp1_reverse.csv, exp1_reverse_raw.csv, exp1_reverse.json
  kernels  EXP2_KERNELS.md, exp2_kernels.csv, exp2_kernels_raw.csv, exp2_kernels.json,
           exp2_kernel_list.csv (one row per kernel per config), traces/*.json

    python gemm_experiments.py reverse              # add --profile for kernel columns
    python gemm_experiments.py kernels

Nsight Systems instead of torch.profiler (the two cannot trace at the same time):
    nsys profile -t cuda,nvtx -o results/exp2_nsys python gemm_experiments.py kernels --nsys --repeats 1
    nsys stats -r cuda_gpu_kern_sum,cuda_gpu_trace results/exp2_nsys.nsys-rep
Each config then runs inside an NVTX range named like QKV_projection_M64_fp16.
"""
import argparse
import json
import re
import statistics

import torch

import gemm_sweep as gs
from common import RESULTS_DIR, md_table

REVERSE_LAYERS = [("A (K=8960, N=1536)", 8960, 1536), ("B (K=1536, N=8960)", 1536, 8960)]
REVERSE_M = [32, 64, 128, 256, 512, 1024, 2048]
QKV_LAYER = [("QKV projection", 1536, 2048)]
DENSE_M = [32, 40, 48, 56, 64, 72, 80, 96, 112, 128]
TRACE_DIR = RESULTS_DIR / "traces"
GPU_CATS = ("kernel", "gpu_memset", "gpu_memcpy")


# ---------------------------------------------------------------- profiling

def slug(s):
    return re.sub(r"\W+", "_", s).strip("_")


def _gpu_events(trace_path, exclude):
    """GPU activities (kernels, memsets, memcpys) from a torch.profiler chrome trace."""
    with open(trace_path, encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("traceEvents", []) if isinstance(data, dict) else data
    out = []
    for e in events:
        if e.get("ph") != "X" or e.get("cat") not in GPU_CATS or e.get("name") in exclude:
            continue
        a = e.get("args", {})
        out.append({"name": e["name"], "cat": e["cat"], "dur_us": float(e.get("dur", 0.0)),
                    "grid": tuple(a["grid"]) if "grid" in a else None,
                    "block": tuple(a["block"]) if "block" in a else None,
                    "registers": a.get("registers per thread"),
                    "shared_mem": a.get("shared memory")})
    return out


def profile_calls(fn, flush, calls, trace_path, exclude=frozenset()):
    """Run fn() `calls` times under torch.profiler; return the GPU activities launched."""
    from torch.profiler import ProfilerActivity, profile
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            if flush is not None:
                flush.bitwise_not_()  # evict L2; this kernel is filtered out via `exclude`
            fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    return _gpu_events(trace_path, exclude)


def nsys_calls(fn, flush, calls, tag):
    """Run fn() `calls` times inside an NVTX range, for Nsight Systems to record."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push(tag)
    for _ in range(calls):
        if flush is not None:
            flush.bitwise_not_()
        fn()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()


def kernel_summary(events, calls):
    """Group GPU activities by (name, grid, block); per-call launch count and GPU time."""
    groups = {}
    for e in events:
        groups.setdefault((e["name"], e["grid"], e["block"]), []).append(e)
    kernels = []
    for (name, grid, block), evs in groups.items():
        d = [e["dur_us"] for e in evs]
        kernels.append({"name": name, "cat": evs[0]["cat"], "grid": grid, "block": block,
                        "registers": evs[0]["registers"], "shared_mem": evs[0]["shared_mem"],
                        "launches": len(d), "launches_per_call": len(d) / calls,
                        "dur_us_mean": statistics.mean(d),
                        "dur_us_std": statistics.stdev(d) if len(d) > 1 else 0.0,
                        "dur_us_min": min(d)})
    return {"kernels": kernels, "launches_per_call": len(events) / calls,
            "gpu_time_us_per_call": sum(e["dur_us"] for e in events) / calls}


def profile_configs(layers, m_list, plans, args, flush):
    """{(layer, M, dtype): kernel_summary} from torch.profiler (empty with --nsys)."""
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    exclude = frozenset()
    if flush is not None and not args.nsys:
        # Names of the flush's own GPU activities, so they can be removed from GEMM traces.
        exclude = frozenset(e["name"] for e in profile_calls(
            lambda: None, flush, 3, TRACE_DIR / "flush_only.json"))
    profiles = {}
    for layer, K, N in layers:
        for dtype in gs.DTYPES:
            for M in m_list:
                shape = gs.exec_shape(plans, layer, K, N, M, dtype)
                if shape is None:
                    continue
                fn, _ = gs.make_gemm(dtype, M, K, N, shape)
                tag = f"{slug(layer)}_M{M}_{dtype}"
                if args.nsys:
                    nsys_calls(fn, flush, args.profile_calls, tag)
                    continue
                events = profile_calls(fn, flush, args.profile_calls,
                                       TRACE_DIR / f"{tag}.json", exclude)
                profiles[(layer, M, dtype)] = kernel_summary(events, args.profile_calls)
    return profiles


def kernel_ids(profiles):
    """Short IDs (K1, K2, ...) in order of first appearance: FP16 first, then by M."""
    ids = {}
    for key in sorted(profiles, key=lambda k: (gs.DTYPES.index(k[2]), k[0], k[1])):
        for k in profiles[key]["kernels"]:
            ids.setdefault(k["name"], f"K{len(ids) + 1}")
    return ids


def dims(t):
    return "x".join(map(str, t)) if t else "n/a"


def kernel_columns(profiles, ids):
    headers = ["Kernels", "Launches/call", "Grid", "Block", "Kernel time/call (us)"]

    def cells(layer, M, dtype):
        p = profiles.get((layer, M, dtype))
        if not p:
            return ["n/a"] * len(headers)
        ks = p["kernels"]
        return [" + ".join(ids[k["name"]] for k in ks), f"{p['launches_per_call']:g}",
                "; ".join(dims(k["grid"]) for k in ks), "; ".join(dims(k["block"]) for k in ks),
                gs.num(p["gpu_time_us_per_call"])]

    return headers, cells


def legend_section(profiles, ids):
    info = {}
    for (layer, M, dtype), p in profiles.items():
        for k in p["kernels"]:
            d = info.setdefault(k["name"], {"dtypes": set(), "uses": set(),
                                            "regs": k["registers"], "smem": k["shared_mem"]})
            d["dtypes"].add(dtype)
            d["uses"].add((layer, M))
    def used_at(uses):
        layers = sorted({l for l, _ in uses})
        return "; ".join(f"{l.split()[0]}: " + ", ".join(str(M) for M in sorted(
            M for ll, M in uses if ll == l)) for l in layers)

    rows = [[ids[n], f"`{n}`", "/".join(sorted(d["dtypes"])), used_at(d["uses"]),
             d["regs"], d["smem"]]
            for n, d in sorted(info.items(), key=lambda x: int(ids[x[0]][1:]))]
    return ["## Kernel legend\n",
            md_table(["ID", "Kernel", "Dtype", "Used at M", "Registers/thread",
                      "Shared mem (B)"], rows), ""]


def changes_section(profiles, ids, layers, m_list):
    out = ["## Kernel selection changes\n"]
    for layer, _, _ in layers:
        for dtype in gs.DTYPES:
            prev = None
            for M in m_list:
                p = profiles.get((layer, M, dtype))
                if not p:
                    continue
                sig = " + ".join(ids[k["name"]] for k in p["kernels"])
                if prev and sig != prev[1]:
                    out.append(f"- {layer}, {dtype.upper()}: M = {prev[0]} -> {M}: "
                               f"{prev[1]} -> {sig}")
                prev = (M, sig)
    if len(out) == 1:
        out.append("The same kernels were used across the whole sweep.")
    return out + [""]


def kernel_list_rows(profiles, ids):
    return [{"layer": l, "M": M, "dtype": dt, "kernel_id": ids[k["name"]], "kernel": k["name"],
             "type": k["cat"], "grid": dims(k["grid"]), "block": dims(k["block"]),
             "registers": k["registers"], "shared_mem": k["shared_mem"],
             "launches": k["launches"], "launches_per_call": k["launches_per_call"],
             "dur_us_mean": k["dur_us_mean"], "dur_us_std": k["dur_us_std"],
             "dur_us_min": k["dur_us_min"]}
            for (l, M, dt), p in profiles.items() for k in p["kernels"]]


def profile_notes(args):
    if args.nsys:
        return ["- Kernels: recorded by Nsight Systems; each config ran inside an NVTX range "
                "named `<layer>_M<M>_<dtype>`. See `nsys stats` output."]
    return [f"- Kernels: separate pass after timing. Each config: 3 warm-up calls, then "
            f"{args.profile_calls} calls under torch.profiler (CUPTI). Duration = GPU kernel time; "
            "grid/block from the trace. L2 flushed before each call with an elementwise kernel "
            "identified in a flush-only session and removed. Launches/call = GPU activities / calls. "
            "Traces in `results/traces/` (open in https://ui.perfetto.dev).",
            "- Kernel time/call sums kernel durations only; event latency also includes gaps "
            "between kernels when a call launches more than one."]


# ---------------------------------------------------------------- Experiment 1

def traffic_section(by_key, m_list):
    (a, Ka, Na), (b, Kb, Nb) = REVERSE_LAYERS
    mb = lambda x: gs.num(x / 1e6, 2)
    out = ["## Memory traffic (minimum: each operand moved once)\n",
           "Weights are identical in A and B. Activations (M x K, read) and outputs (M x N, "
           "written) swap sizes. INT8 writes int32 (4 B) outputs, so B's wide output costs "
           "INT8 more than FP16.\n"]
    for dtype in gs.DTYPES:
        table, w = [], None
        for M in m_list:
            ra, rb = by_key.get((a, M, dtype)), by_key.get((b, M, dtype))
            if not (ra and rb):
                continue
            w = ra["bytes_weight"]
            table.append([M, mb(ra["bytes_act"]), mb(ra["bytes_out"]), mb(ra["bytes_total"]),
                          gs.num(ra["arith_intensity"]), mb(rb["bytes_act"]), mb(rb["bytes_out"]),
                          mb(rb["bytes_total"]), gs.num(rb["arith_intensity"])])
        if table:
            out += [f"### {dtype.upper()} (weights {mb(w)} MB in both)\n",
                    md_table(["M", "A act MB", "A out MB", "A total MB", "A AI",
                              "B act MB", "B out MB", "B total MB", "B AI"], table), ""]
    return out


def compare_section(by_key, ratios, m_list):
    (a, _, _), (b, _, _) = REVERSE_LAYERS
    out = ["## A vs B\n",
           "B/A = B latency / A latency, computed per run, mean ± std: above 1 means B is slower.\n"]
    for dtype in gs.DTYPES:
        unit = gs.UNIT[dtype]
        table = []
        for M in m_list:
            ra, rb = by_key.get((a, M, dtype)), by_key.get((b, M, dtype))
            if not (ra and rb):
                continue
            table.append([M, gs.pm(ra["latency_us_mean"], ra["latency_us_std"]),
                          gs.pm(rb["latency_us_mean"], rb["latency_us_std"]),
                          gs.pm(*ratios[(M, dtype)], nd=3),
                          gs.num(ra["throughput_useful"], 2), gs.num(rb["throughput_useful"], 2),
                          gs.num(ra["pct_of_empirical"], 0), gs.num(rb["pct_of_empirical"], 0)])
        out += [f"### {dtype.upper()}\n",
                md_table(["M", "A latency us", "B latency us", "B/A", f"A {unit}", f"B {unit}",
                          "A % of empirical", "B % of empirical"], table), ""]
    return out


def reverse_markdown(meta, theo, emp, plans, rows, speedups, ratios, checks, profiles, args):
    by_key = gs.index_rows(rows)
    out = gs.header("Experiment 1: reversed Down projection, FP16 vs INT8", meta)
    out += ["## Configurations\n",
            md_table(["Config", "K (reduction)", "N (output)", "Weights", "FLOPs"],
                     [[l, f"{K:,}", f"{N:,}", f"{K * N:,}", f"2 x M x {K * N:,}"]
                      for l, K, N in REVERSE_LAYERS]), ""]
    out += gs.ceilings_section(theo, emp) + traffic_section(by_key, REVERSE_M)
    out += compare_section(by_key, ratios, REVERSE_M) + gs.padding_section(plans)
    ids = kernel_ids(profiles) if profiles else {}
    extra_h, extra = kernel_columns(profiles, ids) if profiles else ((), None)
    for layer, K, N in REVERSE_LAYERS:
        out.append(f"## {layer}\n")
        for dtype in gs.DTYPES:
            out += [f"### {dtype.upper()}\n",
                    gs.metrics_table(by_key, layer, dtype, REVERSE_M, checks, extra_h, extra), ""]
    if profiles:
        out += legend_section(profiles, ids) + changes_section(profiles, ids, REVERSE_LAYERS,
                                                               REVERSE_M)
    out += gs.speedup_section(REVERSE_LAYERS, REVERSE_M, speedups)
    out += gs.method_section(profile_notes(args) if args.profile or args.nsys else ())
    return "\n".join(out) + "\n"


def exp_reverse(args):
    meta, theo, emp, flush = gs.setup(args)
    layers = REVERSE_LAYERS
    plans = gs.int8_plans(layers, REVERSE_M, args.int8_pad_m)
    run_medians, raw, checks = gs.run_sweep(layers, REVERSE_M, plans, args, flush)
    rows = gs.summarise_all(layers, REVERSE_M, plans, run_medians, theo, emp)
    speedups = gs.int8_speedups(layers, REVERSE_M, run_medians)
    (a, _, _), (b, _, _) = layers
    ratios = {(M, dt): gs.paired_stats(run_medians[(b, M, dt)], run_medians[(a, M, dt)])
              for M in REVERSE_M for dt in gs.DTYPES
              if (a, M, dt) in run_medians and (b, M, dt) in run_medians}
    profiles = {}
    if args.profile or args.nsys:
        print("profiling kernels ...")
        profiles = profile_configs(layers, REVERSE_M, plans, args, flush)
    ids = kernel_ids(profiles)
    gs.save_outputs("exp1_reverse", meta, theo, emp, plans, rows, raw, checks, speedups, extra={
        "b_over_a": [{"M": M, "dtype": dt, "mean": s[0], "std": s[1]}
                     for (M, dt), s in ratios.items()],
        "kernels": kernel_list_rows(profiles, ids)})
    gs.write_report("EXP1_REVERSE.md", reverse_markdown(
        meta, theo, emp, plans, rows, speedups, ratios, checks, profiles, args))


# ---------------------------------------------------------------- Experiment 2

def kernels_markdown(meta, theo, emp, plans, rows, speedups, checks, profiles, args):
    by_key = gs.index_rows(rows)
    layer, K, N = QKV_LAYER[0]
    out = gs.header(f"Experiment 2: kernel selection, {layer} (K = {K:,}, N = {N:,})", meta)
    out += gs.ceilings_section(theo, emp) + gs.padding_section(plans)
    ids = kernel_ids(profiles)
    extra_h, extra = kernel_columns(profiles, ids) if profiles else ((), None)
    for dtype in gs.DTYPES:
        out += [f"## {dtype.upper()}\n",
                gs.metrics_table(by_key, layer, dtype, DENSE_M, checks, extra_h, extra), ""]
    if profiles:
        out += changes_section(profiles, ids, QKV_LAYER, DENSE_M) + legend_section(profiles, ids)
    else:
        out += ["Kernel data: see the Nsight Systems report (`--nsys` mode).\n"]
    out += gs.speedup_section(QKV_LAYER, DENSE_M, speedups)
    out += gs.method_section(profile_notes(args))
    return "\n".join(out) + "\n"


def exp_kernels(args):
    meta, theo, emp, flush = gs.setup(args)
    plans = gs.int8_plans(QKV_LAYER, DENSE_M, args.int8_pad_m)
    run_medians, raw, checks = gs.run_sweep(QKV_LAYER, DENSE_M, plans, args, flush)
    rows = gs.summarise_all(QKV_LAYER, DENSE_M, plans, run_medians, theo, emp)
    speedups = gs.int8_speedups(QKV_LAYER, DENSE_M, run_medians)
    print("profiling kernels ...")
    profiles = profile_configs(QKV_LAYER, DENSE_M, plans, args, flush)
    ids = kernel_ids(profiles)
    klist = kernel_list_rows(profiles, ids)
    gs.write_csv(RESULTS_DIR / "exp2_kernel_list.csv", klist)
    gs.save_outputs("exp2_kernels", meta, theo, emp, plans, rows, raw, checks, speedups,
                    extra={"kernels": klist})
    gs.write_report("EXP2_KERNELS.md", kernels_markdown(
        meta, theo, emp, plans, rows, speedups, checks, profiles, args))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="experiment", required=True)
    for name, helptext in [("reverse", "Experiment 1: reversed Down projection"),
                           ("kernels", "Experiment 2: QKV dense sweep + kernel selection")]:
        p = gs.add_common_args(sub.add_parser(name, help=helptext))
        p.add_argument("--profile-calls", type=int, default=20,
                       help="GEMM calls recorded per config when profiling")
        p.add_argument("--nsys", action="store_true",
                       help="skip torch.profiler; mark configs with NVTX ranges for Nsight Systems")
        if name == "reverse":
            p.add_argument("--profile", action="store_true",
                           help="also record kernels (torch.profiler) for A and B")
    args = ap.parse_args()
    gs.check_args(ap, args)
    {"reverse": exp_reverse, "kernels": exp_kernels}[args.experiment](args)


if __name__ == "__main__":
    main()
