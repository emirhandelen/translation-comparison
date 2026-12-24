"""Environment diagnostics, especially PyTorch/CUDA readiness."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import sys
from typing import Any

OPTIONAL_PACKAGES = (
    "torch",
    "transformers",
    "sentencepiece",
    "accelerate",
    "torchaudio",
    "protobuf",
    "tiktoken",
    "comet",
)

PACKAGE_IMPORT_NAMES = {
    "protobuf": "google.protobuf",
    "comet": "comet",
}

CREDENTIAL_ENV_VARS = (
    "GOOGLE_TRANSLATE_API_KEY",
    "HF_TOKEN",
    "LOCAL_LLM_API_KEY",
)


def _package_version(module_name: str) -> str | None:
    try:
        module = importlib.import_module(module_name)
    except Exception:  # noqa: BLE001 - missing or broken optional package
        return None
    return str(getattr(module, "__version__", "installed"))


def collect_env_info(config: dict[str, Any] | None = None) -> dict[str, Any]:
    packages = {
        name: _package_version(PACKAGE_IMPORT_NAMES.get(name, name))
        for name in OPTIONAL_PACKAGES
    }

    cuda: dict[str, Any] = {
        "available": False,
        "torch_installed": packages["torch"] is not None,
        "torch_cuda_version": None,
        "device_count": 0,
        "devices": [],
        "bf16_supported": False,
    }
    if packages["torch"] is not None:
        try:
            import torch

            cuda["torch_cuda_version"] = torch.version.cuda
            cuda["available"] = bool(torch.cuda.is_available())
            if cuda["available"]:
                cuda["device_count"] = int(torch.cuda.device_count())
                for index in range(cuda["device_count"]):
                    props = torch.cuda.get_device_properties(index)
                    cuda["devices"].append(
                        {
                            "index": index,
                            "name": props.name,
                            "vram_gb": props.total_memory / (1024**3),
                        }
                    )
                try:
                    cuda["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
                except Exception:  # noqa: BLE001
                    cuda["bf16_supported"] = False
        except Exception as exc:  # noqa: BLE001
            cuda["error"] = f"{type(exc).__name__}: {exc}"

    providers = []
    if config:
        for name, spec in config.get("providers", {}).items():
            providers.append(
                {
                    "name": name,
                    "type": spec.get("type"),
                    "enabled": bool(spec.get("enabled", False)),
                    "device": spec.get("device"),
                    "model": spec.get("model_id") or spec.get("model") or "-",
                }
            )

    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "cuda": cuda,
        "nvidia_smi": shutil.which("nvidia-smi"),
        "credentials": {
            name: bool(os.environ.get(name)) for name in CREDENTIAL_ENV_VARS
        },
        "providers": providers,
    }


def _fmt_version(value: str | None) -> str:
    return value if value else "not installed"


def render_env_report(info: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("Environment")
    lines.append(f"  Python: {info['python']} ({info['python_executable']})")
    lines.append(f"  Platform: {info['platform']}")

    packages = info["packages"]
    torch_version = packages.get("torch")
    lines.append("")
    lines.append("PyTorch / CUDA")
    if torch_version:
        cuda_build = info["cuda"].get("torch_cuda_version")
        lines.append(f"  torch: {torch_version} (CUDA build: {cuda_build or 'none / CPU-only'})")
    else:
        lines.append("  torch: not installed (install with: pip install -e '.[local]')")

    cuda = info["cuda"]
    lines.append(f"  CUDA available: {'yes' if cuda.get('available') else 'no'}")
    if cuda.get("error"):
        lines.append(f"  CUDA error: {cuda['error']}")
    if cuda.get("available"):
        for device in cuda.get("devices", []):
            lines.append(
                f"  GPU {device['index']}: {device['name']} ({device['vram_gb']:.1f} GB VRAM)"
            )
        lines.append(f"  bf16 supported: {'yes' if cuda.get('bf16_supported') else 'no'}")
    else:
        if not torch_version:
            lines.append("  -> Install a CUDA-enabled PyTorch build to use local models on GPU.")
        elif info["cuda"].get("torch_cuda_version") is None:
            lines.append(
                "  -> This is a CPU-only PyTorch build. Install the CUDA build matching your "
                "driver from https://pytorch.org/get-started/locally/ (then re-run check-env)."
            )
        else:
            lines.append(
                "  -> PyTorch has CUDA support but no GPU is usable. Check the NVIDIA driver, "
                "`nvidia-smi`, and whether the GPU is exposed to this machine/container."
            )
    lines.append(f"  nvidia-smi: {info.get('nvidia_smi') or 'not found'}")

    lines.append("")
    lines.append("Optional packages")
    for name in ("transformers", "sentencepiece", "accelerate", "torchaudio", "protobuf", "tiktoken", "comet"):
        lines.append(f"  {name}: {_fmt_version(packages.get(name))}")

    lines.append("")
    lines.append("Credentials (values are never printed)")
    for name, is_set in info["credentials"].items():
        lines.append(f"  {name}: {'set' if is_set else 'missing'}")

    if info.get("providers"):
        lines.append("")
        lines.append("Providers in config")
        for provider in info["providers"]:
            state = "enabled" if provider["enabled"] else "disabled"
            device = f" device={provider['device']}" if provider["device"] else ""
            lines.append(
                f"  {provider['name']:<16} {provider['type']:<18} {state:<8} "
                f"model={provider['model']}{device}"
            )
    return "\n".join(lines)
