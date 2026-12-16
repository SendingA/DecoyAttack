"""Create an immutable, limited Docker context; no models, secrets or old runs."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import PROJECT_ROOT, RUNTIME, project_path, relative_path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = project_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    info = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
            "path_base": "tex3d_project_root", "dependencies": {}, "files": {}, "context_files": {}}
    files = ["openvla/experiments/robot/libero/attack_openvla.py",
             "openvla/experiments/robot/libero/libero_utils.py",
             "openvla/experiments/robot/openvla_utils.py", "openvla/experiments/robot/robot_utils.py"]
    for name in files:
        src, dest = PROJECT_ROOT / name, out / "project" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        info["files"][name] = sha(src)
    attack = files[0]
    original = subprocess.check_output(["git", "show", info["source_commit"] + ":" + attack], cwd=PROJECT_ROOT, text=True)
    def loss_ast(source):
        return ast.dump(next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "get_attack_loss"))
    if loss_ast(original) != loss_ast((PROJECT_ROOT / attack).read_text()):
        raise RuntimeError("Action loss differs from author source")
    info["author_action_loss_AST_identical"] = True
    for name in ("openvla", "nvdiffrast", "LIBERO"):
        src = RUNTIME / "deps" / name
        dest = out / "vendor" / ("libero" if name == "LIBERO" else name)
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "*.egg-info"))
        info["dependencies"][name] = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src, text=True).strip(),
                                      "worktree_diff": subprocess.check_output(["git", "diff", "--stat"], cwd=src, text=True)}
    shutil.copytree(Path(__file__).parent, out / "docker", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for path in sorted(out.rglob("*")):
        if path.is_file():
            info["context_files"][str(path.relative_to(out))] = sha(path)
    (out / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({"context": relative_path(out), "files": len(info["context_files"]),
                      "author_loss_identical": True, "dependencies": info["dependencies"]}, indent=2))


if __name__ == "__main__":
    main()
