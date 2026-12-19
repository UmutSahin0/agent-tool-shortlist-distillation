"""Hardware / software environment probe -> results/environment.json.

GPU info is read with ``nvidia-smi`` (no CUDA context is created, so this does
not allocate GPU memory).
"""
from __future__ import annotations

import importlib.metadata as md
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

PACKAGES = ["torch", "transformers", "accelerate", "bitsandbytes", "catboost", "sentence-transformers",
            "scikit-learn", "rank-bm25", "pydantic", "pytest", "anthropic", "numpy", "pandas"]


def gpu_info() -> list[dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    q = "name,compute_cap,driver_version,memory.total,memory.used,memory.free"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        cuda = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
    except Exception as e:  # noqa: BLE001
        return [{"error": str(e)}]
    cuda_ver = None
    for tok in cuda.split("|"):
        if "CUDA Version" in tok:
            cuda_ver = tok.split("CUDA Version:")[-1].strip()
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        gpus.append({"name": p[0], "compute_capability": p[1], "driver": p[2], "total_mib": int(p[3]),
                     "used_mib": int(p[4]), "free_mib": int(p[5]), "driver_cuda_version": cuda_ver})
    return gpus


def pkg_versions() -> dict[str, str | None]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def probe(llm_info: dict | None = None) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "cpu": platform.processor(), "cpu_count_logical": psutil.cpu_count(),
        "ram_total_gb": round(vm.total / 2**30, 1), "ram_available_gb": round(vm.available / 2**30, 1),
        "gpus": gpu_info(), "packages": pkg_versions(), "llm": llm_info,
        "catboost_device": "CPU", "embedder_device": "CPU",
        "notes": [],
    }
    try:
        import torch
        info["torch_cuda_build"] = torch.version.cuda
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        info["torch_cuda_build"] = None
    if vm.total < 16 * 2**30:
        info["notes"].append("WARNING: less than 16 GB system RAM")
    if vm.available < 4 * 2**30:
        info["notes"].append(f"WARNING: only {info['ram_available_gb']} GB RAM available right now")
    if platform.system() == "Windows":
        info["notes"].append("Windows native: bitsandbytes/local-GPU path untested here; WSL2/Linux preferred.")
    return info


def write_environment(path: Path, llm_info: dict | None = None) -> dict:
    info = probe(llm_info)
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
