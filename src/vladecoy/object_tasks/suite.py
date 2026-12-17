"""Append task IDs 10--14 while preserving the standard Object suite IDs."""

from dataclasses import fields
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

from .definitions import SCHEMA, SUITE_NAME, TASK_SPECS, TaskSpec


class ExtendedTask(NamedTuple):
    name: str
    language: str
    problem: str
    problem_folder: str
    bddl_file: str
    init_states_file: str


class ExtendedObjectSuite:
    def __init__(self, output_dir, original_suite=None):
        self.output_dir = Path(output_dir).resolve()
        self.manifest = json.loads((self.output_dir / "manifest.json").read_text())
        if (self.manifest.get("schema") != SCHEMA
                or self.manifest.get("task_order_index") != 0
                or self.manifest.get("original_task_count") != 10):
            raise ValueError("Expected the canonical Object extension manifest with original IDs 0--9")
        rows = self.manifest["tasks"]
        if [row["task_id"] for row in rows] != [spec.task_id for spec in TASK_SPECS]:
            raise ValueError("New task IDs must be consecutive 10--14")
        if original_suite is None:
            from libero.libero import benchmark
            original_suite = benchmark.get_benchmark_dict()["libero_object"](task_order_index=0)
        if original_suite.n_tasks != 10 or getattr(original_suite, "task_order_index", 0) != 0:
            raise ValueError("Original suite must have the canonical ten tasks in order 0")
        self.original_suite = original_suite
        self.name, self.n_tasks, self.task_order_index = SUITE_NAME, 15, 0
        self.task_embs = None
        self._specs, self._rows = {}, {}
        self.tasks = [original_suite.get_task(index) for index in range(10)]
        keys = {field.name for field in fields(TaskSpec)}
        for row in rows:
            spec = TaskSpec(**{key: value for key, value in row.items() if key in keys})
            bddl = self._artifact_path(row["bddl_file"])
            if hashlib.sha256(bddl.read_bytes()).hexdigest() != row["bddl_sha256"]:
                raise ValueError(f"BDDL digest mismatch for task {spec.task_id}")
            self._artifact_path(row["init_states_file"])
            self._specs[spec.task_id], self._rows[spec.task_id] = spec, row
            self.tasks.append(ExtendedTask(spec.name, spec.language, "Libero", str(bddl.parent),
                                           bddl.name, row["init_states_file"]))

    def _artifact_path(self, value):
        relative = Path(value)
        path = (self.output_dir / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(self.output_dir):
            raise ValueError("Task artifact paths must be relative and remain inside the output directory")
        return path

    def _validate_id(self, task_id):
        if type(task_id) is not int or not 0 <= task_id < self.n_tasks:
            raise IndexError(f"Task ID must be in 0..{self.n_tasks - 1}")

    def get_num_tasks(self):
        return self.n_tasks

    def get_task(self, task_id):
        self._validate_id(task_id)
        return self.tasks[task_id]

    def get_task_spec(self, task_id):
        self._validate_id(task_id)
        return self._specs.get(task_id)

    def get_task_names(self):
        return [task.name for task in self.tasks]

    def get_task_problems(self):
        return [task.problem for task in self.tasks]

    def get_task_bddl_files(self):
        return [task.bddl_file for task in self.tasks]

    def get_task_bddl_file_path(self, task_id):
        self._validate_id(task_id)
        if task_id < 10:
            return self.original_suite.get_task_bddl_file_path(task_id)
        return str(self._artifact_path(self._rows[task_id]["bddl_file"]))

    def get_task_init_states(self, task_id):
        self._validate_id(task_id)
        if task_id < 10:
            return self.original_suite.get_task_init_states(task_id)
        import numpy as np
        path = self._artifact_path(self._rows[task_id]["init_states_file"])
        states = np.load(path, allow_pickle=False)
        if states.ndim != 2 or states.size == 0 or not np.isfinite(states).all():
            raise ValueError("Initial states must be a nonempty finite two-dimensional array")
        return states

    def get_task_demonstration(self, task_id):
        self._validate_id(task_id)
        if task_id < 10:
            return self.original_suite.get_task_demonstration(task_id)
        raise FileNotFoundError("No demonstrations have been recorded for the new pick/place tasks")

    def set_task_embs(self, task_embs):
        self.task_embs = task_embs

    def get_task_emb(self, task_id):
        self._validate_id(task_id)
        return self.task_embs[task_id]

    def make_env(self, task_id, **kwargs):
        self._validate_id(task_id)
        from libero.libero.envs import OffScreenRenderEnv
        args = {"bddl_file_name": self.get_task_bddl_file_path(task_id), **kwargs}
        return OffScreenRenderEnv(**args)


def register_extended_suite(output_dir):
    """Opt in to benchmark.get_benchmark_dict()['libero_object_extended']."""
    from libero.libero import benchmark

    class LIBERO_OBJECT_EXTENDED(ExtendedObjectSuite):
        def __init__(self, task_order_index=0):
            if task_order_index != 0:
                raise ValueError("The extended suite preserves canonical task IDs; use task_order_index=0")
            super().__init__(output_dir)

    benchmark.register_benchmark(LIBERO_OBJECT_EXTENDED)
    return LIBERO_OBJECT_EXTENDED
