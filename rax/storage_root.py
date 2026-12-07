"""The directory that holds session artifacts.

`RAX_ARTIFACT_ROOT` selects it explicitly; otherwise it is `~/.local/share/rax`.
"""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ENVIRONMENT = "RAX_ARTIFACT_ROOT"
VISION_MODELS_ENV = "RAX_VISION_MODELS_DIR"


def artifact_root() -> Path:
    configured = os.environ.get(ENVIRONMENT)
    if configured:
        return Path(configured).resolve()
    return (Path.home() / ".local/share/rax").resolve()


def vision_models_dir() -> Path:
    """Directory of locally staged TensorRT/ONNX vision models (never downloaded mid-run)."""
    configured = os.environ.get(VISION_MODELS_ENV)
    if configured:
        return Path(configured).expanduser().resolve()
    return (artifact_root() / "vision-models").resolve()


def require_artifact_path(path, what="Session artifacts") -> Path:
    path = Path(path).resolve()
    root = artifact_root()
    if not path.is_relative_to(root):
        raise ValueError(f"{what} must be under {root} (set {ENVIRONMENT} to change it)")
    return path
