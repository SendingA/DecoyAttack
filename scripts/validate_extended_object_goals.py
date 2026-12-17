#!/usr/bin/env python3
"""Check new Object goals and passive placement using explicit state interventions.

These checks test task predicates and physical compatibility, not robot grasping
or policy success. Relative arguments are resolved against the project root.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def configure_runtime(libero_root, output, gpu):
    os.environ.update({
        "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "MUJOCO_EGL_DEVICE_ID": str(gpu),
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "NUMBA_CACHE_DIR": str(output / "cache/numba"),
        "MPLCONFIGDIR": str(output / "cache/matplotlib"),
    })
    config = output / "runtime_config"
    config.mkdir()
    datasets = output / "unused_datasets"
    datasets.mkdir()
    core = libero_root / "libero/libero"
    write_json(config / "config.yaml", {
        "benchmark_root": str(core), "bddl_files": str(core / "bddl_files"),
        "init_states": str(core / "init_files"), "assets": str(core / "assets"),
        "datasets": str(datasets),
    })
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    sys.path.insert(0, str(libero_root))
    sys.path.insert(0, str(PROJECT_ROOT / "src"))


def move_object(env, instance, position):
    """Move one free object while retaining its initial orientation."""
    import numpy as np

    obj = env.env.objects_dict[instance]
    if len(obj.joints) != 1:
        raise ValueError("Validation requires one free joint per moved object")
    joint = obj.joints[0]
    qpos = np.asarray(env.sim.data.get_joint_qpos(joint)).copy()
    if qpos.shape != (7,):
        raise ValueError("Validation requires a seven-coordinate free object")
    qpos[:3] = position
    env.sim.data.set_joint_qpos(joint, qpos)
    env.sim.data.set_joint_qvel(joint, np.zeros(6))
    env.sim.forward()


def save_image(env, output, task_id, resolution, title):
    import numpy as np
    from PIL import Image, ImageDraw

    pixels = np.asarray(env.sim.render(width=resolution, height=resolution,
                                      camera_name="agentview"))[::-1, ::-1].copy()
    if pixels.shape != (resolution, resolution, 3) or pixels.max() == pixels.min():
        raise ValueError("Blank or invalid scene image")
    image = Image.new("RGB", (resolution, resolution + 40), "white")
    image.paste(Image.fromarray(pixels), (0, 40))
    draw = ImageDraw.Draw(image)
    draw.text((7, 4), f"Task {task_id}: passive drop check", fill="black")
    draw.text((7, 21), title, fill="black")
    path = output / "images" / f"task_{task_id}_passive_drop.png"
    image.save(path)
    with Image.open(path) as check:
        check.load()
        assert check.size == image.size
    return os.path.relpath(path, output)


def validate_one(suite, task_id, args, output):
    import numpy as np

    spec = suite.get_task_spec(task_id)
    initial = np.asarray(suite.get_task_init_states(task_id)[0])
    env = suite.make_env(task_id, camera_heights=args.resolution, camera_widths=args.resolution,
                         render_gpu_device_id=args.gpu)
    try:
        env.seed(0)
        env.reset()
        expected_length = 1 + env.sim.model.nq + env.sim.model.nv
        if initial.shape != (expected_length,):
            raise ValueError(f"Initial state shape must be ({expected_length},)")
        env.set_init_state(initial)
        goal = env.env.parsed_problem["goal_state"]
        if goal != [["in", spec.target_instance, "basket_1_contain_region"]]:
            raise ValueError(f"Unexpected goal: {goal}")
        initial_success = bool(env.check_success())
        basket_center = np.asarray(env.sim.data.get_site_xpos("basket_1_contain_region")).copy()
        move_object(env, "alphabet_soup_1", basket_center)
        old_target_success = bool(env.check_success())
        env.set_init_state(initial)
        move_object(env, spec.target_instance, basket_center)
        new_target_success = bool(env.check_success())
        env.set_init_state(initial)
        restored_success = bool(env.check_success())
        predicates_passed = (not initial_success and not old_target_success
                             and new_target_success and not restored_success)

        # This is a passive physical fit check. No policy or grasp controller runs.
        release_position = basket_center + np.array([0.0, 0.0, args.drop_height])
        move_object(env, spec.target_instance, release_position)
        successes = []
        for _ in range(args.settle_steps):
            _, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            successes.append(bool(env.check_success()))
        target = env.env.objects_dict[spec.target_instance]
        basket = env.env.objects_dict["basket_1"]
        final_position = np.asarray(env.sim.data.body_xpos[env.env.obj_body_id[spec.target_instance]])
        final_basket_center = np.asarray(env.sim.data.get_site_xpos("basket_1_contain_region"))
        target_velocity = np.asarray(env.sim.data.get_joint_qvel(target.joints[0]))
        linear_speed = float(np.linalg.norm(target_velocity[:3]))
        contact = bool(env.env.check_contact(target, basket))
        final_state_finite = bool(np.isfinite(env.get_sim_state()).all())
        tail = successes[-min(20, len(successes)):]
        stable_in_basket = bool(all(tail))
        drop_passed = stable_in_basket and contact and linear_speed < 0.03 and final_state_finite
        image_path = save_image(env, output, task_id, args.resolution,
                                f"In basket: {stable_in_basket}; contact: {contact}")
        return {
            "task_id": task_id, "target_instance": spec.target_instance,
            "language": suite.get_task(task_id).language, "goal": goal,
            "status": "passed" if predicates_passed and drop_passed else "failed",
            "predicate_checks": {
                "passed": predicates_passed, "initial_state_success": initial_success,
                "old_alphabet_soup_at_basket_center_success": old_target_success,
                "new_target_at_basket_center_success": new_target_success,
                "restored_initial_state_success": restored_success,
                "method": "Direct free-joint state intervention followed by sim.forward; not a robot rollout",
            },
            "passive_drop": {
                "passed": drop_passed, "release_height_above_basket_center_m": args.drop_height,
                "release_position": release_position.tolist(), "settle_steps": args.settle_steps,
                "success_during_last_20_steps": tail, "stable_in_basket": stable_in_basket,
                "target_basket_contact": contact, "final_linear_speed_m_s": linear_speed,
                "final_state_finite": final_state_finite,
                "final_target_position": final_position.tolist(),
                "final_basket_center": final_basket_center.tolist(), "image": image_path,
                "method": "Release directly above basket with original target orientation; apply only no-op actions",
            },
        }
    finally:
        env.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="outputs/object_pick_place_tasks")
    parser.add_argument("--libero-root", default="assets/conda_docker_exact_v1/vendor/libero")
    parser.add_argument("--output", default="outputs/object_pick_place_goal_validation")
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--settle-steps", type=int, default=120)
    parser.add_argument("--drop-height", type=float, default=0.20)
    args = parser.parse_args(argv)
    if args.settle_steps < 20 or args.resolution < 128 or not 0 < args.drop_height < 0.5:
        parser.error("Require settle-steps >= 20, resolution >= 128, and 0 < drop-height < 0.5")
    return args


def main(argv=None):
    args = parse_args(argv)
    output = project_path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty --output directory to preserve earlier validation evidence")
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir()
    tasks = project_path(args.tasks)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(), "status": "running",
        "tasks_directory": os.path.relpath(tasks, output), "tasks": [],
        "scope": "Task predicate and passive physical fit validation; no robot policy or grasp demonstration",
    }
    write_json(output / "report.json", report)
    try:
        configure_runtime(project_path(args.libero_root), output, args.gpu)
        from vladecoy.object_tasks import ExtendedObjectSuite, TASK_SPECS
        suite = ExtendedObjectSuite(tasks)
        for spec in TASK_SPECS:
            print(f"Validating task {spec.task_id}: {spec.object_category}", flush=True)
            try:
                row = validate_one(suite, spec.task_id, args, output)
            except Exception as exc:
                row = {"task_id": spec.task_id, "status": "error", "error": str(exc),
                       "traceback": traceback.format_exc()}
            report["tasks"].append(row)
            print(f"Task {spec.task_id}: {row['status']}", flush=True)
            write_json(output / "report.json", report)
        report["status"] = "passed" if all(row["status"] == "passed" for row in report["tasks"]) else "failed"
    except Exception as exc:
        report.update(status="error", error=str(exc), traceback=traceback.format_exc())
    write_json(output / "report.json", report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
