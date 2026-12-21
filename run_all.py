"""Run everything and write results/REPORT.md (+ JSON files next to it)."""
import argparse
import datetime

import benchmarks
import env_report
import hardware_table
from common import RESULTS_DIR, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="smaller sizes, faster run")
    args = ap.parse_args()

    print("[1/3] environment report ...")
    env = env_report.collect(args.gpu)
    save_json("env.json", env)
    parts = [f"# GPU hardware investigation\n\nGenerated {datetime.datetime.now():%Y-%m-%d %H:%M} "
             f"on `{env['host']['hostname']}`.\n", env_report.to_markdown(env)]

    if env["gpu"].get("other_compute_processes"):
        parts.insert(1, "> **Warning:** other processes were using the GPU during this run; "
                        "measured numbers may be low.\n")

    if not env["pytorch"].get("cuda_available"):
        parts.append("\n**CUDA is not available to PyTorch: hardware table and benchmarks skipped.**")
    else:
        print("[2/3] benchmarks ...")
        bench = benchmarks.collect(args.gpu, args.quick)
        save_json("benchmarks.json", bench)
        print("[3/3] hardware table ...")
        hw = hardware_table.collect(args.gpu)
        save_json("hardware.json", hw)
        parts += [hardware_table.to_markdown(hw, bench), benchmarks.to_markdown(bench)]

    RESULTS_DIR.mkdir(exist_ok=True)
    report = RESULTS_DIR / "REPORT.md"
    report.write_text("\n\n".join(parts) + "\n")
    print(f"done -> {report}")


if __name__ == "__main__":
    main()
