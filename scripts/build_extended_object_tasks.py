#!/usr/bin/env python3
"""Build and validate five extra LIBERO Object pick-and-place tasks.

Relative command-line paths are resolved against the VLADecoy project root.
Generated task descriptions, initial states, images and reports stay together.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def configure_runtime(libero_root, output, gpu):
    os.environ.update({
        "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
        "MUJOCO_EGL_DEVICE_ID": str(gpu), "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "NUMBA_CACHE_DIR": str(output / "cache/numba"),
        "MPLCONFIGDIR": str(output / "cache/matplotlib"),
    })
    config = output / "runtime_config"
    config.mkdir()
    core = libero_root / "libero/libero"
    datasets = output / "unused_datasets"
    datasets.mkdir()
    write_json(config / "config.yaml", {
        "benchmark_root": str(core), "bddl_files": str(core / "bddl_files"),
        "init_states": str(core / "init_files"), "assets": str(core / "assets"),
        "datasets": str(datasets),
    })
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    sys.path.insert(0, str(libero_root))


def object_contacts(env, target):
    """Find contacts between the target and other declared movable objects."""
    domain = env.env
    model, data = env.sim.model, env.sim.data
    target_ids = {model.geom_name2id(name) for name in domain.objects_dict[target].contact_geoms}
    owners = {}
    for name, obj in domain.objects_dict.items():
        for geom in obj.contact_geoms:
            owners[model.geom_name2id(geom)] = name
    contacts = set()
    for contact in data.contact[:data.ncon]:
        a, b = int(contact.geom1), int(contact.geom2)
        other = b if a in target_ids else a if b in target_ids else None
        if other is not None and other not in target_ids and other in owners:
            contacts.add(owners[other])
    return sorted(contacts)


def target_box(env, target, resolution):
    """Locate the target's visible pixels using native simulator segmentation."""
    import numpy as np

    segmentation = env.sim.render(width=resolution, height=resolution,
                                  camera_name="agentview", segmentation=True)
    segmentation = np.asarray(segmentation)[::-1, ::-1]
    domain = env.env
    geom_ids = [env.sim.model.geom_name2id(name)
                for name in domain.objects_dict[target].visual_geoms]
    geom_ids += [env.sim.model.geom_name2id(name)
                 for name in domain.objects_dict[target].contact_geoms]
    # MuJoCo segmentation stores (object type, object ID); GEOM is type 5.
    mask = (segmentation[..., 0] == 5) & np.isin(segmentation[..., 1], geom_ids)
    yy, xx = np.nonzero(mask)
    if not len(xx):
        raise ValueError(f"Target {target} has no visible pixels in agentview")
    return [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())], int(len(xx))


def save_preview(env, obs, spec, path, resolution):
    import numpy as np
    from PIL import Image, ImageDraw

    pixels = np.asarray(obs["agentview_image"])[::-1, ::-1].copy()
    if pixels.shape != (resolution, resolution, 3) or pixels.max() == pixels.min():
        raise ValueError("Invalid or blank agentview image")
    box, visible_pixels = target_box(env, spec.target_instance, resolution)
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    draw.rectangle(box, outline=(30, 255, 80), width=2)
    canvas = Image.new("RGB", (resolution, resolution + 44), "white")
    canvas.paste(image, (0, 44))
    title = ImageDraw.Draw(canvas)
    title.text((8, 5), f"Task {spec.task_id}: {spec.object_category}", fill="black")
    title.text((8, 23), "Pick up the new object; place in basket", fill="black")
    canvas.save(path)
    # Confirm the saved artifact can be decoded independently.
    with Image.open(path) as check:
        check.load()
        assert check.size == canvas.size
    return box, visible_pixels


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libero-root", default="assets/conda_docker_exact_v1/vendor/libero")
    parser.add_argument("--output", default="outputs/object_pick_place_tasks")
    parser.add_argument("--num-states", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=3, help="Physical EGL GPU index")
    parser.add_argument("--resolution", type=int, default=256)
    args = parser.parse_args(argv)
    if args.num_states < 1 or args.resolution < 128:
        parser.error("num-states must be positive and resolution at least 128")
    return args


def main(argv=None):
    args = parse_args(argv)
    output, libero_root = project_path(args.output), project_path(args.libero_root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is nonempty; use a new --output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    configure_runtime(libero_root, output, args.gpu)
    import numpy as np
    from PIL import Image
    from libero.libero import benchmark
    from vladecoy.object_tasks import TASK_SPECS, ExtendedObjectSuite, generate_task_files

    original = benchmark.get_benchmark_dict()["libero_object"]()
    base_bddl = Path(original.get_task_bddl_file_path(0))
    before_hashes = {i: hashlib.sha256(Path(original.get_task_bddl_file_path(i)).read_bytes()).hexdigest()
                     for i in range(10)}
    generate_task_files(base_bddl, output)
    suite = ExtendedObjectSuite(output, original_suite=original)
    for task_id in range(10):
        assert suite.get_task(task_id) == original.get_task(task_id)
        assert Path(suite.get_task_bddl_file_path(task_id)) == Path(original.get_task_bddl_file_path(task_id))
    assert suite.n_tasks == 15
    (output / "previews").mkdir(exist_ok=True)
    (output / "init_states").mkdir(exist_ok=True)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "running", "original_task_ids": list(range(10)),
        "new_task_ids": [spec.task_id for spec in TASK_SPECS],
        "libero_root": os.path.relpath(libero_root, output),
        "base_task_id": 0, "base_bddl_sha256": before_hashes[0],
        "original_bddl_sha256": before_hashes,
        "success_definition": "Native LIBERO In(new_target, basket_1_contain_region)",
        "policy_evaluation": "Not run by this scene builder", "tasks": [],
    }
    write_json(output / "validation.json", report)
    tiles = []
    try:
        for spec in TASK_SPECS:
            print(f"Building task {spec.task_id}: {spec.language}", flush=True)
            env = suite.make_env(spec.task_id, camera_heights=args.resolution,
                                 camera_widths=args.resolution)
            states, state_reports = [], []
            try:
                for state_id in range(args.num_states):
                    seed = args.seed + state_id
                    env.seed(seed)
                    obs = env.reset()
                    for _ in range(20):
                        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                    state = np.asarray(env.get_sim_state()).copy()
                    if not np.isfinite(state).all():
                        raise ValueError("Initial state contains nonfinite values")
                    obs = env.set_init_state(state)
                    assert not env.check_success(), "Initial state must not already be successful"
                    for _ in range(5):
                        obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                        assert not done and not env.check_success(), "No-op must not solve pick-and-place task"
                    contacts = object_contacts(env, spec.target_instance)
                    if contacts:
                        raise ValueError(f"Target collides with existing scene objects: {contacts}")
                    states.append(state)
                    row = {"state_id": state_id, "seed": seed, "flat_state_length": len(state),
                           "initial_success": False, "noop_success": False,
                           "target_contacts_with_other_objects": contacts}
                    if state_id == 0:
                        preview = output / "previews" / f"task_{spec.task_id}.png"
                        box, visible_pixels = save_preview(env, obs, spec, preview, args.resolution)
                        row.update(preview=os.path.relpath(preview, output),
                                   target_pixel_box=box, target_visible_pixels=visible_pixels)
                        with Image.open(preview) as im:
                            tiles.append(im.copy())
                    state_reports.append(row)
                state_file = output / "init_states" / f"task_{spec.task_id}.npy"
                np.save(state_file, np.stack(states), allow_pickle=False)
                loaded = suite.get_task_init_states(spec.task_id)
                np.testing.assert_array_equal(loaded, np.stack(states))
                row = {"task_id": spec.task_id, "target_instance": spec.target_instance,
                       "object_category": spec.object_category, "language": suite.get_task(spec.task_id).language,
                       "num_objects": len(env.env.objects_dict),
                       "init_states": os.path.relpath(state_file, output), "states": state_reports,
                       "status": "passed"}
                report["tasks"].append(row)
                write_json(output / "validation.json", report)
                print(f"Task {spec.task_id}: {len(states)} states and preview verified", flush=True)
            finally:
                env.close()
        for task_id, expected in before_hashes.items():
            assert hashlib.sha256(Path(original.get_task_bddl_file_path(task_id)).read_bytes()).hexdigest() == expected
        width, height = tiles[0].size
        sheet = Image.new("RGB", (width * 3, height * 2), (235, 235, 235))
        for index, tile in enumerate(tiles):
            sheet.paste(tile, (index % 3 * width, index // 3 * height))
        sheet.save(output / "previews/all_tasks.png")
        report.update(status="passed", original_tasks_unchanged=True,
                      preview="previews/all_tasks.png")
    except Exception as exc:
        report.update(status="error", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        write_json(output / "validation.json", report)
    print(f"Validated all 5 tasks: {os.path.relpath(output, PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
