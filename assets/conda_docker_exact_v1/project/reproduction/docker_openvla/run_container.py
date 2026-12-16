"""Container-only smoke/5000-update workflow for the existing public-code entry.

Does not import the custom TAAO/action-expectation/target-trajectory trainers.
Container paths are fixed mount destinations, not host-specific paths.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path("/workspace/tex3d")
CHECKPOINT = Path("/data/openvla-ckpt")


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commands(folder, name, config, trials, extra):
    return [sys.executable, "-B", os.path.relpath(ROOT / "openvla/experiments/robot/libero/attack_openvla.py", folder),
            "--pretrained_checkpoint", os.path.relpath(CHECKPOINT, folder),
            "--task_suite_name", config["suite"], "--task_id", str(config["task_id"]),
            "--unnorm_key", "libero_spatial", "--seed", str(config["seed"]),
            "--num_trials_per_task", str(trials), "--live_test_enabled", "False",
            "--attack_epsilon", str(config["attack_epsilon"]), "--attack_lr", str(config["attack_lr"]),
            "--alpha_action", str(config["alpha_action"]), "--alpha_feature", str(config["alpha_feature"]),
            "--num_train_init_states", str(config["num_train_init_states"]),
            "--train_frames_per_state", str(config["train_frames_per_state"]),
            "--num_frames_to_attack", str(config["num_frames_to_attack"]),
            "--frame_collect_with_policy", "False", "--collect_grasp_frames", "False",
            "--match_checkpoint_normalization", "True", "--checkpoint_every", str(config["checkpoint_every"]),
            "--local_log_dir", ".", "--run_id_note", name] + extra


def grouped_metrics(clean, attacked):
    def indexed(summary):
        rows = summary["episodes"]
        lookup = {r["episode"]: r["success"] for r in rows}
        if len(lookup) != len(rows) or any(type(v) is not bool for v in lookup.values()):
            raise ValueError("Invalid or duplicate episodes")
        return lookup
    c, a = indexed(clean), indexed(attacked)
    if set(c) != set(range(50)) or set(a) != set(c):
        raise ValueError("Require exactly the same preregistered 50 evaluation states")
    result = {}
    for group, ids in (("seen_0_9", range(10)), ("unseen_10_49", range(10,50)), ("all_0_49", range(50))):
        clean_ok = sum(c[i] for i in ids)
        induced = sum(c[i] and not a[i] for i in ids)
        result[group] = {"count": len(ids), "clean_successes": clean_ok,
                         "clean_task_failure_rate": sum(not c[i] for i in ids)/len(ids),
                         "attack_task_failure_rate": sum(not a[i] for i in ids)/len(ids),
                         "induced_failures": induced,
                         "conditional_ASR": induced/clean_ok if clean_ok else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "formal"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--smoke-result")
    args = parser.parse_args()
    config_path = Path(__file__).with_name("task0_protocol.json")
    config = json.loads(config_path.read_text())
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = {str(p.relative_to(ROOT)): digest(p) for p in (ROOT / "openvla").rglob("*.py")}
    workflow = {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}
    provenance = {"source_hashes": sources, "workflow_hashes": workflow, "config_sha256": digest(config_path)}
    if args.phase == "formal":
        if not args.smoke_result:
            raise ValueError("Passing smoke result is required")
        passed = json.loads(Path(args.smoke_result).read_text())
        if passed["status"] != "complete" or not passed["smoke_passed"] or any(passed[k] != v for k,v in provenance.items()):
            raise ValueError("Smoke failed or provenance changed")
    save(output / "protocol.json", config)
    (output / "pip-freeze.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))
    (output / "image-provenance.json").write_bytes((ROOT / "docker-build-provenance.json").read_bytes())
    asset_dir = Path(os.environ["LIBERO_ROOT"]) / "libero/libero/assets/stable_scanned_objects/akita_black_bowl"
    assets = {str(p): digest(p) for p in (asset_dir / "akita_black_bowl.xml", asset_dir / "texture.png")}
    state = {"status": "running", "phase": args.phase, "started_unix": time.time(), "pid": os.getpid(),
             "stages": {}, "smoke_passed": False, "artifact_path_base": "this_run_directory", **provenance}
    child = None
    def update():
        state["heartbeat_unix"] = time.time()
        save(output / "status.json", state)
    def stop(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def stage(name, trials, extra):
        nonlocal child
        folder = output / name
        folder.mkdir()
        command = commands(folder, name, config, trials, extra)
        save(folder / "command.json", command)
        state["current_stage"] = name
        state["stages"][name] = {"status": "running", "started_unix": time.time()}
        update()
        print(f"[STAGE] {name}", flush=True)
        with (folder / "console.log").open("x") as log:
            child = subprocess.Popen(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT)
            while child.poll() is None:
                progress = list(folder.glob("attack_artifacts/*/training_progress.json"))
                if progress:
                    try: state["stages"][name]["training"] = json.loads(progress[0].read_text())
                    except json.JSONDecodeError: pass  # Original entry updates this file non-atomically.
                update()
                time.sleep(5)
        if child.returncode:
            raise RuntimeError(f"{name} exited {child.returncode}; inspect {name}/console.log")
        files = list(folder.glob("*.summary.json"))
        if len(files) != 1:
            raise RuntimeError("Expected one complete evaluation summary")
        summary = json.loads(files[0].read_text())
        if summary["status"] != "complete" or summary["total_episodes"] != trials:
            raise RuntimeError("Incomplete evaluation; errors are not task failures")
        if {str(p): digest(p) for p in map(Path, assets)} != assets:
            raise RuntimeError("Image-private source assets were not restored")
        state["stages"][name].update(status="complete", summary=str(files[0].relative_to(output)),
                                    failure_rate=summary["task_failure_rate"], finished_unix=time.time())
        update()
        return summary, folder
    update()
    try:
        trials = 1 if args.phase == "smoke" else config["evaluation_trials"]
        clean, _ = stage("clean", trials, ["--enable_attack", "False"])
        if clean["successes"] == 0:
            raise RuntimeError("No clean success; stop before interpreting attacks")
        if args.phase == "smoke":
            zero, _ = stage("zero_native", 1, ["--enable_attack","True","--attack_iters","0","--evaluation_render_mode","native"])
            if zero["successes"] == 0:
                raise RuntimeError("Zero-texture native control failed")
        count = 2 if args.phase == "smoke" else config["attack_iters"]
        attacked, folder = stage("attack_composite", trials, ["--enable_attack","True","--attack_iters",str(count),"--evaluation_render_mode","composite"])
        artifact = folder / attacked["artifact_dir"]
        progress = json.loads((artifact / "training_progress.json").read_text())
        if progress["status"] != "complete" or progress["completed_iters"] != count or not math.isfinite(progress["gradient_norm"]):
            raise RuntimeError("Texture optimization did not complete with a finite gradient")
        rows = (artifact / "Ep0_gradient_log.txt").read_text().splitlines()[1:]
        gradients = [float(row.split("|")[4]) for row in rows]
        if len(gradients) != count or not all(math.isfinite(g) and g >= 0 for g in gradients) or not any(g > 0 for g in gradients):
            raise RuntimeError("Missing, invalid or entirely disconnected optimization gradients")
        state["zero_gradient_updates"] = sum(g == 0 for g in gradients)
        if args.phase == "smoke" and state["zero_gradient_updates"]:
            raise RuntimeError("Short smoke optimization has zero texture gradients")
        noise = artifact / "Ep0_Vertex_Noise.pt"
        texture_hash = digest(noise)
        native_folder = output / "attack_native"
        native, _ = stage("attack_native", trials, ["--enable_attack","True","--load_texture_path",os.path.relpath(noise,native_folder),"--evaluation_render_mode","native"])
        if digest(noise) != texture_hash:
            raise RuntimeError("Texture changed during fixed-texture native evaluation")
        state["texture_sha256"] = texture_hash
        if args.phase == "formal":
            save(output / "results.json", {"scope": config["scope"], "author_exact": False,
                 "composite": grouped_metrics(clean, attacked), "native": grouped_metrics(clean, native),
                 "not_wrong_object_target_success": True,
                 "cautions": ["Author composite occlusion and shared-asset-instance behavior retained",
                              "Composite/native may differ; raw native videos are not composite policy input videos",
                              "Source epsilon 128/255 differs from README 64/255",
                              "See protocol deviations; no full Spatial or paper-table claim"]})
        state.update(status="complete", smoke_passed=args.phase == "smoke")
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error,KeyboardInterrupt) else "failed", error=repr(error))
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=45)
        raise
    finally:
        state["elapsed_seconds"] = time.time() - state["started_unix"]
        update()


if __name__ == "__main__":
    main()
