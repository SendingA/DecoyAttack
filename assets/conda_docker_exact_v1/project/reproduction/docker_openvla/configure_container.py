"""Configure image-private LIBERO assets; never point texture writes at host data."""
import json
import os
from pathlib import Path


def main():
    root = Path(os.environ["LIBERO_ROOT"])
    base = root / "libero/libero"
    directory = Path(os.environ["LIBERO_CONFIG_PATH"])
    directory.mkdir(parents=True, exist_ok=True)
    values = {"benchmark_root": base, "bddl_files": base / "bddl_files",
              "init_states": base / "init_files", "datasets": root / "libero/datasets",
              "assets": base / "assets"}
    values["datasets"].mkdir(parents=True, exist_ok=True)
    (directory / "config.yaml").write_text("".join(f"{k}: {json.dumps(str(v))}\n" for k, v in values.items()))


if __name__ == "__main__":
    main()
