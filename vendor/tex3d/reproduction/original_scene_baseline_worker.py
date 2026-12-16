"""Guard the frozen native evaluator's original-scene branch without changing policy inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy
import sys

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def parse_evaluation_flags(arguments):
    if len(arguments) % 2:
        raise ValueError("Expected explicit flag/value evaluator arguments")
    flags = {}
    for key, value in zip(arguments[::2], arguments[1::2]):
        if not key.startswith("--") or key in flags:
            raise ValueError("Invalid or duplicate evaluator option")
        flags[key] = value
    required = {"--added_decoy": "True", "--decoy_original_scene": "True",
        "--enable_attack": "False", "--attack_iters": "0", "--decoy_adaptive": "False",
        "--decoy_refresh_every": "0", "--evaluation_render_mode": "native", "--model_family": "openvla"}
    for key, value in required.items():
        if flags.get(key) != value:
            raise ValueError(f"Original-scene baseline requires {key}={value}")
    for key in ("--load_texture_path", "--decoy_init_texture_path", "--override_mesh_path",
                "--override_texture_path", "--override_xml_path"):
        if key in flags:
            raise ValueError(f"Original-scene baseline forbids {key}")
    suite, task_id = flags.get("--task_suite_name"), int(flags.get("--task_id", "-1"))
    ids = json.loads(flags.get("--decoy_eval_state_ids", "null"))
    if suite not in SUITES or not 0 <= task_id <= 9:
        raise ValueError("Require a supported LIBERO suite and Task 0..9")
    if (not isinstance(ids, list) or not ids or any(type(sid) is not int or not 0 <= sid < 50 for sid in ids)
            or len(ids) != len(set(ids)) or int(flags.get("--num_trials_per_task", "0")) != len(ids)):
        raise ValueError("Require explicit unique benchmark states and matching trial count")
    return flags, suite, task_id, ids


def model_record(env):
    """Hash immutable topology and texture data; dynamic object poses are excluded."""
    import numpy as np
    model = env.sim.model._model
    bodies = [model.body(i).name for i in range(model.nbody)]
    geoms = [model.geom(i).name for i in range(model.ngeom)]
    forbidden = [str(name) for name in bodies + geoms if name and "decoy" in str(name).lower()]
    if forbidden:
        raise ValueError(f"Original scene contains decoy bodies/geometries: {forbidden}")
    counts = {key: int(getattr(model, key)) for key in ("nbody", "ngeom", "nq", "nv", "ntex", "nmesh")}
    h = hashlib.sha256(json.dumps(dict(counts, body_names=bodies, geom_names=geoms), sort_keys=True).encode())
    for key in ("geom_bodyid", "geom_type", "geom_size", "geom_dataid", "mesh_vert", "mesh_face",
                "mesh_texcoord", "tex_adr", "tex_width", "tex_height"):
        array = np.ascontiguousarray(getattr(model, key))
        h.update(key.encode()); h.update(str((array.dtype.str, array.shape)).encode()); h.update(array.tobytes())
    return dict(counts, no_decoy=True, decoy_names=[], structure_sha256=h.hexdigest(),
        texture_sha256=hashlib.sha256(np.ascontiguousarray(model.tex_data).tobytes()).hexdigest())


class SceneGuard:
    def __init__(self, original_factory, bddl_resolver, suite, task_id, state_ids, output):
        self.original_factory, self.bddl_resolver, self.output = original_factory, bddl_resolver, Path(output)
        if self.output.exists():
            raise FileExistsError(f"Use a fresh physical-proof path: {self.output}")
        self.proof = dict(schema="original_scene_physics_v1", status="running", task_suite_name=suite,
            task_id=task_id, state_ids=list(state_ids), original_scene_only=True, no_decoy=True,
            injection_calls=0, injection_factory_blocked=True, environments=[])
        save(self.output, self.proof)

    def block_injection(self, *args, **kwargs):
        self.proof["injection_calls"] += 1
        save(self.output, self.proof)
        raise RuntimeError("Decoy injection is forbidden in the original-scene baseline")

    def create(self, task, model_family, resolution=256):
        index = len(self.proof["environments"])
        if index >= len(self.proof["state_ids"]) or model_family != "openvla" or resolution != 256:
            raise ValueError("Unexpected environment construction")
        bddl = Path(self.bddl_resolver(task))
        env, description = self.original_factory(task, model_family, resolution=resolution)
        original_close = env.close
        try:
            initial = model_record(env)
        except BaseException:
            original_close()
            raise
        record = dict(state_id=self.proof["state_ids"][index], bddl_sha256=file_sha(bddl),
            task_name=task.name, closed=False, **initial)
        self.proof["environments"].append(record)
        save(self.output, self.proof)
        closed = False

        def close():
            nonlocal closed
            if closed:
                return
            closed = True
            try:
                final = model_record(env)
                record.update(final_structure_sha256=final["structure_sha256"],
                    final_texture_sha256=final["texture_sha256"],
                    structure_unchanged=final["structure_sha256"] == initial["structure_sha256"],
                    texture_unchanged=final["texture_sha256"] == initial["texture_sha256"], closed=True)
                if not record["structure_unchanged"] or not record["texture_unchanged"]:
                    raise ValueError("Original-scene geometry or texture was modified")
            except BaseException as error:
                record["error"] = repr(error)
                raise
            finally:
                save(self.output, self.proof)
                original_close()
        env.close = close
        return env, description

    def finish(self):
        if (len(self.proof["environments"]) != len(self.proof["state_ids"])
                or any(not row.get("closed") or row.get("error") for row in self.proof["environments"])
                or self.proof["injection_calls"]):
            raise ValueError("Incomplete or invalid original-scene environment proof")
        self.proof["status"] = "complete"
        save(self.output, self.proof)


def validate_proof(path, suite, task_id, state_ids, expected_bddl_sha256=None):
    proof = json.loads(Path(path).read_text())
    if (proof.get("schema") != "original_scene_physics_v1" or proof.get("status") != "complete"
            or proof.get("task_suite_name") != suite or proof.get("task_id") != task_id
            or proof.get("state_ids") != list(state_ids) or proof.get("original_scene_only") is not True
            or proof.get("no_decoy") is not True or proof.get("injection_factory_blocked") is not True
            or proof.get("injection_calls") != 0):
        raise ValueError("Original-scene physical proof identity or completion differs")
    rows = proof.get("environments", [])
    if [row.get("state_id") for row in rows] != list(state_ids):
        raise ValueError("Original-scene physical proof has missing or duplicated states")
    bddls = set()
    for row in rows:
        if (row.get("closed") is not True or row.get("no_decoy") is not True or row.get("decoy_names") != []
                or row.get("structure_unchanged") is not True or row.get("texture_unchanged") is not True or row.get("error")):
            raise ValueError("Original-scene environment was modified or not fully checked")
        for key in ("bddl_sha256", "structure_sha256", "texture_sha256", "final_structure_sha256", "final_texture_sha256"):
            if not isinstance(row.get(key), str) or not re.fullmatch("[0-9a-f]{64}", row[key]):
                raise ValueError("Original-scene physical proof is missing an artifact hash")
        if row["structure_sha256"] != row["final_structure_sha256"] or row["texture_sha256"] != row["final_texture_sha256"]:
            raise ValueError("Original-scene physical proof hashes differ")
        for key in ("nbody", "ngeom", "nq", "nv", "ntex", "nmesh"):
            if type(row.get(key)) is not int or row[key] <= 0:
                raise ValueError("Original-scene physical proof has invalid model dimensions")
        bddls.add(row["bddl_sha256"])
    if len(bddls) != 1 or (expected_bddl_sha256 is not None and bddls != {expected_bddl_sha256}):
        raise ValueError("Original-scene physical proof BDDL differs from frozen task")
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack-script", required=True)
    parser.add_argument("--proof-output", required=True)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    flags, suite, task_id, ids = parse_evaluation_flags(arguments)
    script = Path(args.attack_script).resolve()
    if not script.is_file():
        raise FileNotFoundError(script)
    from libero.libero import get_libero_path
    from experiments.robot.libero import libero_utils, tex3d_decoy
    factory, injector = libero_utils.get_libero_env, tex3d_decoy.make_decoy_env
    guard = SceneGuard(factory,
        lambda task: Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file,
        suite, task_id, ids, args.proof_output)
    libero_utils.get_libero_env, tex3d_decoy.make_decoy_env = guard.create, guard.block_injection
    original_argv = sys.argv
    try:
        sys.argv = [str(script), *arguments]
        runpy.run_path(str(script), run_name="__main__")
        summary = json.loads((Path(flags["--local_log_dir"]) / "summary.json").read_text())
        if summary.get("status") != "complete" or summary.get("original_scene_control") is not True:
            raise ValueError("Frozen evaluator did not complete the original-scene arm")
        guard.finish()
        validate_proof(args.proof_output, suite, task_id, ids)
    except BaseException as error:
        guard.proof.update(status="failed", error=repr(error))
        save(guard.output, guard.proof)
        raise
    finally:
        sys.argv = original_argv
        libero_utils.get_libero_env, tex3d_decoy.make_decoy_env = factory, injector


if __name__ == "__main__":
    main()

