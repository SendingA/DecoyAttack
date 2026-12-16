"""Project-relative paths, independent of the caller's working directory."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    """Anchor a relative setting to tex3d/, preserving absolute overrides."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def configured_path(name, default):
    return project_path(os.environ.get(name) or default)


def relative_path(value, base=PROJECT_ROOT):
    """Portable path for commands/manifests, relative to an explicit base."""
    # Do not dereference executable symlinks: a venv's bin/python must not
    # become its base interpreter and silently lose the selected environment.
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return os.path.relpath(path, project_path(base))


RUNTIME = configured_path("TEX3D_RUNTIME", "../tex3d_runtime")
