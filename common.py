"""Shared helpers: shell calls, nvidia-smi queries, result files, markdown tables."""
import json
import subprocess
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run(cmd, timeout=60):
    """Run a command, return stdout (stripped) or None on any failure."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def nvsmi_query(fields, gpu=0):
    """Query nvidia-smi --query-gpu for one GPU. Returns {field: value} or {}."""
    out = run(["nvidia-smi", f"--id={gpu}", f"--query-gpu={','.join(fields)}",
               "--format=csv,noheader,nounits"])
    if not out:
        return {}
    vals = [v.strip() for v in out.splitlines()[0].split(",")]
    return dict(zip(fields, vals))


def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def save_json(name, data):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(data, indent=2, default=str))
    return path


def load_json(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


def fmt(x, nd=1):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return str(x)


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(fmt(c) for c in r) + " |")
    return "\n".join(lines)
