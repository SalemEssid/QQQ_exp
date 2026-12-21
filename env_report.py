"""Environment report: GPU, CUDA, PyTorch and profiling-tool availability."""
import argparse
import os
import platform
import re
import shutil

from common import md_table, nvsmi_query, run, save_json

GPU_FIELDS = [
    "name", "driver_version", "memory.total", "clocks.max.sm", "clocks.max.memory",
    "pcie.link.gen.max", "pcie.link.width.max", "power.limit", "compute_mode",
    "mig.mode.current", "persistence_mode",
]
PROFILING_TOOLS = ["nvidia-smi", "nvcc", "nsys", "ncu", "nvprof", "dcgmi", "nvtop"]


def gpu_info(gpu):
    info = {"nvidia_smi": shutil.which("nvidia-smi") is not None}
    info["all_gpus"] = (run(["nvidia-smi", "-L"]) or "").splitlines()
    info.update(nvsmi_query(GPU_FIELDS, gpu))
    q = run(["nvidia-smi", "-q", f"--id={gpu}"]) or ""
    m = re.search(r"Virtualization Mode\s*:\s*(.+)", q)
    info["virtualization_mode"] = m.group(1).strip() if m else None
    # Unlicensed vGPU guests get CUDA disabled after the grace period.
    m = re.search(r"License Status\s*:\s*(.+)", q)
    info["vgpu_license_status"] = m.group(1).strip() if m else None
    # CUDA needs /dev/nvidia-uvm (nvidia_uvm module) and read/write on the device nodes.
    for dev in ["/dev/nvidiactl", f"/dev/nvidia{gpu}", "/dev/nvidia-uvm"]:
        if os.name == "posix":
            info[dev] = ("rw ok" if os.access(dev, os.R_OK | os.W_OK)
                         else "no permission" if os.path.exists(dev) else "missing")
    # Other processes on the GPU matter on a shared VM: they skew measurements.
    apps = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader"])
    info["other_compute_processes"] = apps.splitlines() if apps else []
    return info


def cuda_info():
    info = {"CUDA_HOME": os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")}
    # Highest CUDA version the installed driver supports (nvidia-smi header).
    m = re.search(r"CUDA Version:\s*([\d.]+)", run(["nvidia-smi"]) or "")
    info["driver_max_cuda"] = m.group(1) if m else None
    nvcc = run(["nvcc", "--version"])
    m = re.search(r"release ([\d.]+)", nvcc or "")
    info["nvcc_version"] = m.group(1) if m else None
    try:
        import torch
        info["torch_cuda_runtime"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    except ImportError:
        return info
    drv, rt = info["driver_max_cuda"], info["torch_cuda_runtime"]
    if drv and rt:
        ver = lambda s: tuple(int(x) for x in s.split(".")[:2])
        if ver(rt)[0] > ver(drv)[0]:
            info["mismatch"] = (f"torch is built for CUDA {rt} but the driver supports up to {drv}: "
                                f"install a torch build for CUDA <= {drv}")
    return info


def torch_info(gpu):
    try:
        import torch
    except ImportError:
        return {"installed": False}
    info = {
        "installed": True,
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "int8_matmul (torch._int_mm)": hasattr(torch, "_int_mm"),
    }
    if not info["cuda_available"]:
        try:
            torch.cuda.init()  # raises with the real reason (e.g. driver too old)
        except Exception as e:
            info["cuda_init_error"] = str(e).splitlines()[0][:200]
    if info["cuda_available"]:
        p = torch.cuda.get_device_properties(gpu)
        info.update({
            "device_name": p.name,
            "compute_capability": f"{p.major}.{p.minor}",
            "sm_count": p.multi_processor_count,
            "total_memory_GiB": round(p.total_memory / 2**30, 2),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "tf32_matmul_allowed": torch.backends.cuda.matmul.allow_tf32,
        })
    return info


def profiling_info():
    info = {f"{t} on PATH": shutil.which(t) is not None for t in PROFILING_TOOLS}
    # ncu/CUPTI counters are admin-only unless RmProfilingAdminOnly=0 (Linux).
    params = "/proc/driver/nvidia/params"
    if os.path.exists(params):
        with open(params) as f:
            m = re.search(r"RmProfilingAdminOnly:\s*(\d)", f.read())
        info["RmProfilingAdminOnly"] = m.group(1) if m else None
    if hasattr(os, "geteuid"):
        info["running_as_root"] = os.geteuid() == 0
    # Does torch.profiler actually capture CUDA kernels (CUPTI working)?
    try:
        import torch
        from torch.profiler import ProfilerActivity, profile
        if torch.cuda.is_available():
            x = torch.randn(1024, 1024, device="cuda")
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                x @ x
                torch.cuda.synchronize()
            n = sum(1 for e in prof.events()
                    if e.device_type == torch.autograd.DeviceType.CUDA)
            info["torch.profiler CUDA kernels captured"] = n
            info["torch.profiler works"] = n > 0
        else:
            info["torch.profiler works"] = "no CUDA"
    except Exception as e:  # report, never crash the report
        info["torch.profiler works"] = f"error: {e}"
    return info


def collect(gpu=0):
    return {
        "host": {"hostname": platform.node(), "os": platform.platform(),
                 "python": platform.python_version(), "cpu_count": os.cpu_count()},
        "gpu": gpu_info(gpu),
        "cuda": cuda_info(),
        "pytorch": torch_info(gpu),
        "profiling": profiling_info(),
    }


def to_markdown(env):
    out = ["## 1. Environment report"]
    for section, data in env.items():
        out.append(f"\n### {section.upper() if section in ('gpu', 'cuda') else section.capitalize()}\n")
        rows = [[k, ", ".join(v) if isinstance(v, list) else v] for k, v in data.items()]
        out.append(md_table(["Item", "Value"], rows))
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    env = collect(args.gpu)
    save_json("env.json", env)
    print(to_markdown(env))
