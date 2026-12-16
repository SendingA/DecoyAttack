"""Project-relative locations; no original workstation paths are defaults."""
from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Project:
    root: Path

    @classmethod
    def discover(cls, root=None):
        return cls(Path(root).expanduser().resolve() if root else Path(__file__).resolve().parents[2])

    def path(self, value):
        value = Path(value).expanduser()
        return value.resolve() if value.is_absolute() else (self.root / value).resolve()

    def relative(self, value, start=None):
        return os.path.relpath(Path(value).absolute(), start or self.root)

    def new_output(self, value):
        folder = self.path(value)
        base = self.root / "outputs/runs"
        if folder == base or not folder.is_relative_to(base):
            raise ValueError("Specify a new subdirectory of outputs/runs/")
        return folder

    @property
    def engine(self):
        return self.root / "vendor/tex3d"

    @property
    def archive(self):
        return self.root / "data/raw/tex3d_runtime/runs"

    @property
    def bundle(self):
        return self.root / "assets/conda_docker_exact_v1"

    @property
    def python(self):
        return self.root / "environment/conda_envs/tex3d-docker-v6/bin/python"

    def checkpoint(self, suite):
        return self.root / "assets/models" / ("openvla-7b-finetuned-" + suite.replace("_", "-"))

