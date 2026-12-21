"""Micro-benchmarks: memory bandwidth, FP16 and INT8 matmul throughput."""
import argparse
import statistics

import torch

from common import md_table, save_json


WARMUP, ITERS = 7, 20


def time_ms(fn, warmup=WARMUP, iters=ITERS):
    """Median runtime of fn() in ms, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def bench_bandwidth(sizes_mib):
    rows = []
    free, _ = torch.cuda.mem_get_info()
    for mib in sizes_mib:
        n = mib * 2**20
        if 2 * n > 0.8 * free:
            continue
        a = torch.empty(n, dtype=torch.uint8, device="cuda")
        b = torch.empty_like(a)
        t = time_ms(lambda: b.copy_(a))
        rows.append({"test": "D2D copy", "size_MiB": mib, "GB/s": 2 * n / (t * 1e-3) / 1e9})
        # Host <-> device over PCIe, pinned memory.
        h = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        t = time_ms(lambda: a.copy_(h, non_blocking=True))
        rows.append({"test": "H2D pinned", "size_MiB": mib, "GB/s": n / (t * 1e-3) / 1e9})
        t = time_ms(lambda: h.copy_(a, non_blocking=True))
        rows.append({"test": "D2H pinned", "size_MiB": mib, "GB/s": n / (t * 1e-3) / 1e9})
        del a, b, h
        torch.cuda.empty_cache()
    return rows


def bench_fp16(sizes):
    rows = []
    for n in sizes:
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)
        t = time_ms(lambda: torch.mm(a, b))
        rows.append({"test": "FP16 GEMM", "N": n, "TFLOPS": 2 * n**3 / (t * 1e-3) / 1e12})
    return rows


def _int8_operands(n):
    a = torch.randint(-128, 127, (n, n), dtype=torch.int8, device="cuda")
    # Column-major B (TN layout) is what cuBLASLt's int8 path expects.
    b = torch.randint(-128, 127, (n, n), dtype=torch.int8, device="cuda").t()
    return a, b


def int8_check():
    """Sanity check torch._int_mm against an exact reference."""
    a, b = _int8_operands(256)
    ref = (a.double() @ b.double()).to(torch.int32)  # exact: |sum| < 2^53
    return bool(torch.equal(torch._int_mm(a, b), ref))


def bench_int8(sizes):
    if not hasattr(torch, "_int_mm"):
        return [{"test": "INT8 GEMM", "N": None, "TOPS": None,
                 "note": "torch._int_mm unavailable (need PyTorch >= 2.1)"}]
    rows = []
    for n in sizes:
        a, b = _int8_operands(n)
        try:
            t = time_ms(lambda: torch._int_mm(a, b))
            rows.append({"test": "INT8 GEMM", "N": n, "TOPS": 2 * n**3 / (t * 1e-3) / 1e12})
        except RuntimeError as e:
            rows.append({"test": "INT8 GEMM", "N": n, "TOPS": None, "note": str(e)[:120]})
    return rows


def collect(gpu=0, quick=False):
    torch.cuda.set_device(gpu)
    sizes = [1024, 2048, 4096] if quick else [1024, 2048, 4096, 8192, 16384]
    bw_sizes = [64, 256] if quick else [64, 256, 1024]
    res = {"device": torch.cuda.get_device_name(gpu), "torch": torch.__version__}
    res["bandwidth"] = bench_bandwidth(bw_sizes)
    res["fp16"] = bench_fp16(sizes)
    try:
        res["int8_correct"] = int8_check() if hasattr(torch, "_int_mm") else None
    except RuntimeError as e:
        res["int8_correct"] = f"error: {e}"
    res["int8"] = bench_int8(sizes)

    def best(rows, key, test=None):
        v = [r[key] for r in rows if r.get(key) and (test is None or r["test"] == test)]
        return max(v) if v else None

    res["peak"] = {
        "D2D GB/s": best(res["bandwidth"], "GB/s", "D2D copy"),
        "H2D GB/s": best(res["bandwidth"], "GB/s", "H2D pinned"),
        "D2H GB/s": best(res["bandwidth"], "GB/s", "D2H pinned"),
        "FP16 TFLOPS": best(res["fp16"], "TFLOPS"),
        "INT8 TOPS": best(res["int8"], "TOPS"),
    }
    return res


def to_markdown(res):
    out = ["## 3. Benchmark results", f"\nDevice: **{res['device']}**, PyTorch {res['torch']}. "
           f"Median of {ITERS} timed runs after {WARMUP} warm-up runs (CUDA events).\n",
           "### Memory bandwidth\n",
           md_table(["Test", "Size (MiB)", "GB/s"],
                    [[r["test"], r["size_MiB"], r["GB/s"]] for r in res["bandwidth"]]),
           "\nD2D copy counts read + write (2 x size).\n",
           "### FP16 GEMM (N x N x N, torch.mm)\n",
           md_table(["N", "TFLOPS"], [[r["N"], r["TFLOPS"]] for r in res["fp16"]]),
           "\n### INT8 GEMM (N x N x N, torch._int_mm, int32 accumulate)\n",
           f"Correctness check vs exact reference: **{res['int8_correct']}**\n",
           md_table(["N", "TOPS", "Note"],
                    [[r["N"], r["TOPS"], r.get("note", "")] for r in res["int8"]])]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="smaller sizes, faster run")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available: run env_report.py to see why.")
    res = collect(args.gpu, args.quick)
    save_json("benchmarks.json", res)
    print(to_markdown(res))
