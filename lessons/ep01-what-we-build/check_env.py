"""
Ep 1: check that your computer is ready for the Build Your Own LLM course.

Run it from VS Code, PyCharm or a terminal:
    python check_env.py

It checks five things:
  1. Python version (the course needs 3.12 or newer)
  2. Course packages, compared with the pinned versions in requirements.txt
  3. PyTorch and the device it will use (NVIDIA GPU, Apple GPU or CPU)
  4. A tiny maths test on that device, including a gradient
  5. Free disk space

Then it tells you which hardware tags (CPU, Colab, GPU16) this machine is
ready for. The report is printed and also saved to outputs/env_report.txt
and outputs/env_report.json next to this file.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_PYTHON = (3, 12)
MIN_FREE_DISK_GB = 10.0
COLAB_MIN_VRAM_GB = 14.0  # a 16 GB T4 reports a little under 15 GB to PyTorch


# ---------------------------------------------------------------------------
# 1. Python version
# ---------------------------------------------------------------------------
def check_python(version_info=sys.version_info) -> dict:
    found = f"{version_info[0]}.{version_info[1]}.{version_info[2]}"
    ok = tuple(version_info[:2]) >= MIN_PYTHON
    return {"found": found, "needed": "3.12 or newer", "ok": ok}


# ---------------------------------------------------------------------------
# 2. Packages compared with requirements.txt
# ---------------------------------------------------------------------------
def find_requirements_file(start: Path = HERE) -> Path | None:
    """Look next to this script first (code ZIP), then in parent folders (GitHub repo)."""
    for folder in [start, *start.parents]:
        candidate = folder / "requirements.txt"
        if candidate.is_file():
            return candidate
    return None


def parse_requirements(path: Path) -> dict[str, str]:
    """Read 'name==version' lines and return {name: version}."""
    pins: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip().lower()] = version.strip()
    return pins


def same_version(installed: str, pinned: str) -> bool:
    """'2.16.0+cu132' counts as 2.16.0: the part after '+' only names the build."""
    return installed.split("+", 1)[0] == pinned


def check_packages(pins: dict[str, str]) -> list[dict]:
    results = []
    for name, pinned in pins.items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed is None:
            status = "MISSING"
        elif same_version(installed, pinned):
            status = "OK"
        else:
            status = "DIFFERENT"
        results.append({"package": name, "pinned": pinned,
                        "installed": installed, "status": status})
    return results


# ---------------------------------------------------------------------------
# 3. PyTorch and the device
# ---------------------------------------------------------------------------
def detect_notebook_service() -> str:
    if "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules:
        return "Google Colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "Kaggle"
    return "local machine"


def check_torch() -> dict:
    try:
        import torch
    except ImportError:
        return {"ok": False, "error": "PyTorch is not installed"}

    info = {"ok": True, "version": torch.__version__, "device": "cpu",
            "gpu_name": None, "vram_gb": None, "bf16": None}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(device="cuda", gpu_name=props.name,
                    vram_gb=round(props.total_memory / 1024**3, 1),
                    bf16=torch.cuda.is_bf16_supported())
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        info.update(device="mps", gpu_name="Apple GPU (Metal)")
    return info


# ---------------------------------------------------------------------------
# 4. A tiny maths test on the device
# ---------------------------------------------------------------------------
def smoke_test(device: str = "cpu", size: int = 256) -> dict:
    """Multiply two matrices and check one gradient, on the chosen device."""
    import torch

    torch.manual_seed(42)
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    start = time.perf_counter()
    c = a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    matmul_ms = (time.perf_counter() - start) * 1000

    # Same product on the CPU: both answers must agree.
    matches_cpu = torch.allclose(c.cpu(), a.cpu() @ b.cpu(), atol=1e-3)

    # Gradient check: for y = sum(w * x), dy/dw is exactly x.
    x = torch.tensor([1.0, 2.0, 3.0], device=device)
    w = torch.tensor([0.5, -1.0, 2.0], device=device, requires_grad=True)
    y = (w * x).sum()
    y.backward()
    grad_ok = torch.equal(w.grad.cpu(), x.cpu())

    return {"device": device, "matrix": f"{size}x{size}",
            "matmul_ms": round(matmul_ms, 2), "matches_cpu": matches_cpu,
            "gradient_ok": grad_ok, "ok": bool(matches_cpu and grad_ok)}


# ---------------------------------------------------------------------------
# 5. Disk space and the hardware tags
# ---------------------------------------------------------------------------
def check_disk(path: Path = HERE) -> dict:
    free_gb = round(shutil.disk_usage(path).free / 1024**3, 1)
    return {"free_gb": free_gb, "needed_gb": MIN_FREE_DISK_GB,
            "ok": free_gb >= MIN_FREE_DISK_GB}


def hardware_tags(device: str, vram_gb: float | None) -> dict[str, str]:
    """Say which course hardware tags this machine can run."""
    tags = {"CPU": "ready"}
    if device == "cuda" and vram_gb is not None and vram_gb >= COLAB_MIN_VRAM_GB:
        tags["Colab"] = "ready on this machine"
        tags["GPU16"] = "ready on this machine"
    elif device in ("cuda", "mps"):
        tags["Colab"] = "use free Google Colab (this GPU is smaller than a T4)"
        tags["GPU16"] = "needs a 16 GB GPU or a paid cloud GPU"
    else:
        tags["Colab"] = "use free Google Colab (no GPU found here)"
        tags["GPU16"] = "needs a 16 GB GPU or a paid cloud GPU"
    return tags


# ---------------------------------------------------------------------------
# Put it together
# ---------------------------------------------------------------------------
def build_report() -> dict:
    report = {
        "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "system": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "running_on": detect_notebook_service(),
        "python": check_python(),
    }

    req_file = find_requirements_file()
    report["packages"] = check_packages(parse_requirements(req_file)) if req_file else []
    report["torch"] = check_torch()
    report["smoke_test"] = smoke_test(report["torch"]["device"]) if report["torch"]["ok"] else None
    report["disk"] = check_disk()
    report["hardware_tags"] = hardware_tags(report["torch"].get("device", "cpu"),
                                            report["torch"].get("vram_gb"))

    # Python, PyTorch and the maths test must pass. Package versions and
    # disk space only give warnings, because Ep 1 can still run without them.
    must_pass = [report["python"]["ok"], report["torch"]["ok"],
                 bool(report["smoke_test"] and report["smoke_test"]["ok"])]
    warnings = [p["package"] for p in report["packages"] if p["status"] != "OK"]
    if not report["disk"]["ok"]:
        warnings.append("disk space")
    if req_file is None:
        warnings.append("requirements.txt not found")

    if not all(must_pass):
        report["result"] = "NOT READY"
    elif warnings:
        report["result"] = "READY WITH WARNINGS"
    else:
        report["result"] = "READY"
    report["warnings"] = warnings
    return report


def format_report(r: dict) -> str:
    """Turn the report into plain ASCII text, so it prints on any console."""
    def mark(ok: bool) -> str:
        return "OK  " if ok else "FAIL"

    lines = [
        "Build Your Own LLM - environment check",
        "=" * 50,
        f"Checked at : {r['checked_at']}",
        f"System     : {r['system']}",
        f"Running on : {r['running_on']}",
        "",
        f"[{mark(r['python']['ok'])}] Python {r['python']['found']} (needs {r['python']['needed']})",
    ]

    t = r["torch"]
    if t["ok"]:
        lines.append(f"[OK  ] PyTorch {t['version']}")
        if t["device"] == "cuda":
            lines.append(f"       Device: NVIDIA GPU - {t['gpu_name']}, "
                         f"{t['vram_gb']} GB, bf16 support: {t['bf16']}")
        elif t["device"] == "mps":
            lines.append(f"       Device: {t['gpu_name']}")
        else:
            lines.append("       Device: CPU (no GPU found)")
    else:
        lines.append(f"[FAIL] {t['error']}")

    s = r["smoke_test"]
    if s:
        lines.append(f"[{mark(s['ok'])}] Maths test on {s['device']}: {s['matrix']} matrix "
                     f"multiply in {s['matmul_ms']} ms, same as CPU: {s['matches_cpu']}, "
                     f"gradient correct: {s['gradient_ok']}")

    d = r["disk"]
    disk_mark = "OK  " if d["ok"] else "WARN"
    lines.append(f"[{disk_mark}] Free disk: {d['free_gb']} GB (course needs about {d['needed_gb']} GB)")

    lines += ["", "Packages (installed vs pinned in requirements.txt)"]
    if not r["packages"]:
        lines.append("  requirements.txt not found next to this script or in a parent folder")
    for p in r["packages"]:
        lines.append(f"  {p['status']:<9} {p['package']:<16} "
                     f"installed {p['installed'] or '-':<14} pinned {p['pinned']}")

    lines += ["", "Hardware tags"]
    for tag, state in r["hardware_tags"].items():
        lines.append(f"  {tag:<6} {state}")

    lines += ["", f"RESULT: {r['result']}"]
    if r["warnings"]:
        lines.append("Warnings: " + ", ".join(r["warnings"]))
        lines.append("Fix: run  pip install -r requirements.txt  inside your virtual environment.")
    return "\n".join(lines)


def save_report(report: dict, text: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "env_report.txt").write_text(text + "\n", encoding="utf-8")
    (out_dir / "env_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check your setup for the Build Your Own LLM course.")
    parser.add_argument("--out-dir", type=Path, default=HERE / "outputs",
                        help="folder for env_report.txt and env_report.json")
    args = parser.parse_args(argv)

    report = build_report()
    text = format_report(report)
    print(text)
    save_report(report, text, args.out_dir)
    print(f"\nSaved: {args.out_dir / 'env_report.txt'}")
    return 1 if report["result"] == "NOT READY" else 0


if __name__ == "__main__":
    sys.exit(main())
