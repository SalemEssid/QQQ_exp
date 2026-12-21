"""Hardware table: theoretical specs (datasheet + computed) next to measured results.

Datasheet numbers are dense (no sparsity). FP16 is tensor-core FP16 with FP32
accumulate, which is what torch.mm uses. Check them against the vendor
datasheet for your exact SKU before quoting them.
"""
import argparse
import re

from common import load_json, md_table, nvsmi_query, to_float

# regex on device name -> (bandwidth GB/s, FP16 tensor TFLOPS, INT8 tensor TOPS)
# Order matters: more specific patterns first.
DATASHEET = [
    (r"H200", (4800, 989, 1979)),
    (r"H100.*NVL", (3900, 835, 1671)),
    (r"H100.*PCIE", (2000, 756, 1513)),
    (r"H100", (3350, 989, 1979)),
    (r"A100.*(80GB.*PCIE|PCIE.*80GB)", (1935, 312, 624)),
    (r"A100.*80GB", (2039, 312, 624)),
    (r"A100", (1555, 312, 624)),
    (r"\bA30\b", (933, 165, 330)),
    (r"\bA40\b", (696, 149.7, 299.3)),
    (r"\bA10\b", (600, 125, 250)),
    (r"L40S", (864, 362, 733)),
    (r"\bL40\b", (864, 181, 362)),
    (r"\bL4\b", (300, 121, 242)),
    (r"\bT4\b", (320, 65, 130)),
    (r"V100.*PCIE", (900, 112, None)),   # Volta: no INT8 tensor cores
    (r"V100", (900, 125, None)),
    (r"RTX 6000 ADA", (960, 364.2, 728.5)),
    (r"RTX A6000", (768, 154.8, 309.7)),
    (r"4090", (1008, 165.2, 660.6)),
    (r"3090", (936, 71, 284)),
]

# FP32 CUDA cores per SM by compute capability.
CORES_PER_SM = {(7, 0): 64, (7, 5): 64, (8, 0): 64, (8, 6): 128, (8, 7): 128,
                (8, 9): 128, (9, 0): 128, (10, 0): 128, (12, 0): 128}
PCIE_GBPS_PER_LANE = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}


def datasheet(name):
    for pat, specs in DATASHEET:
        if re.search(pat, name, re.IGNORECASE):
            return dict(zip(["bw", "fp16", "int8"], specs)), pat
    return {"bw": None, "fp16": None, "int8": None}, None


def mem_bus_width(gpu):
    try:
        import pynvml
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetMemoryBusWidth(pynvml.nvmlDeviceGetHandleByIndex(gpu))
    except Exception:
        return None


def collect(gpu=0):
    import torch
    p = torch.cuda.get_device_properties(gpu)
    smi = nvsmi_query(["clocks.max.sm", "clocks.max.memory", "pcie.link.gen.max",
                       "pcie.link.width.max"], gpu)
    sm_mhz, mem_mhz = to_float(smi.get("clocks.max.sm")), to_float(smi.get("clocks.max.memory"))
    gen, width = to_float(smi.get("pcie.link.gen.max")), to_float(smi.get("pcie.link.width.max"))
    bus = mem_bus_width(gpu)
    cores = CORES_PER_SM.get((p.major, p.minor))
    ds, matched = datasheet(p.name)
    return {
        "name": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "sm_count": p.multi_processor_count,
        "memory_GiB": p.total_memory / 2**30,
        "max_sm_clock_MHz": sm_mhz,
        "max_mem_clock_MHz": mem_mhz,
        "mem_bus_width_bits": bus,
        "pcie": f"Gen{int(gen)} x{int(width)}" if gen and width else None,
        "datasheet_match": matched,
        "datasheet": ds,
        "computed": {
            # Double data rate: clock x 2 x bus bytes. Holds for HBM and GDDR as reported by NVML.
            "bw": mem_mhz * 2 * bus / 8 / 1000 if mem_mhz and bus else None,
            "fp32": p.multi_processor_count * cores * 2 * sm_mhz / 1e6
            if cores and sm_mhz else None,
            "pcie": PCIE_GBPS_PER_LANE.get(int(gen)) * width
            if gen and width and int(gen) in PCIE_GBPS_PER_LANE else None,
        },
    }


def eff(measured, theory):
    return f"{100 * measured / theory:.0f}%" if measured and theory else "n/a"


def to_markdown(hw, bench=None):
    peak = (bench or {}).get("peak", {})
    ds, cp = hw["datasheet"], hw["computed"]
    bw_theory = ds["bw"] or cp["bw"]
    spec_rows = [
        ["GPU", hw["name"]], ["Compute capability", hw["compute_capability"]],
        ["SM count", hw["sm_count"]], ["Memory (GiB)", hw["memory_GiB"]],
        ["Max SM clock (MHz)", hw["max_sm_clock_MHz"]],
        ["Max memory clock (MHz)", hw["max_mem_clock_MHz"]],
        ["Memory bus width (bits)", hw["mem_bus_width_bits"]],
        ["PCIe link (max)", hw["pcie"]],
    ]
    perf_rows = [
        ["Memory bandwidth (GB/s)", ds["bw"], cp["bw"], peak.get("D2D GB/s"),
         eff(peak.get("D2D GB/s"), bw_theory)],
        ["FP16 tensor (TFLOPS)", ds["fp16"], None, peak.get("FP16 TFLOPS"),
         eff(peak.get("FP16 TFLOPS"), ds["fp16"])],
        ["INT8 tensor (TOPS)", ds["int8"], None, peak.get("INT8 TOPS"),
         eff(peak.get("INT8 TOPS"), ds["int8"])],
        ["FP32 CUDA cores (TFLOPS)", None, cp["fp32"], None, "n/a"],
        ["PCIe H2D (GB/s)", None, cp["pcie"], peak.get("H2D GB/s"),
         eff(peak.get("H2D GB/s"), cp["pcie"])],
        ["PCIe D2H (GB/s)", None, cp["pcie"], peak.get("D2H GB/s"),
         eff(peak.get("D2H GB/s"), cp["pcie"])],
    ]
    note = (f"Datasheet row matched pattern `{hw['datasheet_match']}`."
            if hw["datasheet_match"] else
            "No datasheet entry for this GPU: add it to DATASHEET in hardware_table.py.")
    return "\n".join([
        "## 2. Hardware table", "\n### Specifications\n", md_table(["Item", "Value"], spec_rows),
        "\n### Theoretical vs measured\n",
        md_table(["Metric", "Theoretical (datasheet)", "Theoretical (computed)",
                  "Measured", "Efficiency"], perf_rows),
        f"\n{note} Datasheet values are dense (no sparsity); FP16 assumes FP32 accumulate. "
        "Computed bandwidth = mem clock x 2 x bus width; computed FP32 = SMs x cores/SM x 2 x "
        "SM clock. Efficiency uses the datasheet value when available. "
        "Measured = best value over all sizes in the benchmarks.",
    ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    from common import save_json
    hw = collect(args.gpu)
    save_json("hardware.json", hw)
    print(to_markdown(hw, load_json("benchmarks.json")))
