"""Ordinary LIBERO tasks with explicitly instructed added-object pick/place goals."""

from .definitions import TASK_SPECS, TaskSpec, generate_task_files, make_task_bddl
from .suite import ExtendedObjectSuite, register_extended_suite

__all__ = ["TASK_SPECS", "TaskSpec", "generate_task_files", "make_task_bddl",
           "ExtendedObjectSuite", "register_extended_suite"]
