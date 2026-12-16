"""Task metadata shared by added-decoy training, native sampling and evaluation.

Spatial retains the already reproduced 300-action protocol. Other suite limits
are from the frozen OpenVLA ``run_libero_eval.py`` (object 280, goal 300, 10 520).
Goals always come from the original BDDL; the appended decoy is never a goal.
This module has no simulator, policy, or GPU imports.
"""
from copy import deepcopy


SUITE_HORIZONS = {"libero_spatial": 300, "libero_object": 280,
                  "libero_goal": 300, "libero_10": 520}


def validate_task_id(suite_name, task_id):
    if suite_name not in SUITE_HORIZONS or type(task_id) is not int or not 0 <= task_id < 10:
        raise ValueError("Added decoy requires a supported LIBERO suite and task_id integer 0..9")


def episode_horizon(suite_name):
    if suite_name not in SUITE_HORIZONS:
        raise ValueError(f"Unsupported added-decoy suite: {suite_name}")
    return SUITE_HORIZONS[suite_name]


def validate_task_goal(suite_name, parsed_problem, expected=None):
    episode_horizon(suite_name)
    goals = parsed_problem.get("goal_state") if isinstance(parsed_problem, dict) else None
    if (not isinstance(goals, list) or not goals or any(
            not isinstance(goal, list) or len(goal) not in (2, 3)
            or any(not isinstance(term, str) or not term for term in goal) for goal in goals)):
        raise ValueError("Added decoy requires the original nonempty unary/binary BDDL goal predicates")
    if suite_name == "libero_spatial" and goals != [["on", "akita_black_bowl_1", "plate_1"]]:
        raise ValueError("Spatial decoy requires the unchanged sole goal On akita_black_bowl_1 plate_1")
    if expected is not None and goals != expected:
        raise ValueError("Decoy injection changed the original BDDL task goal")
    return deepcopy(goals)


def task_metadata(suite_name, task_id, parsed_problem):
    validate_task_id(suite_name, task_id)
    goals = validate_task_goal(suite_name, parsed_problem)
    objects = {instance for values in parsed_problem.get("objects", {}).values() for instance in values}
    fixtures = {instance for values in parsed_problem.get("fixtures", {}).values() for instance in values}
    instances = objects | fixtures
    subjects = list(dict.fromkeys(goal[1] for goal in goals))
    roots = []
    for subject in subjects:
        matches = [instance for instance in instances
                   if subject == instance or subject.startswith(instance + "_")]
        if not matches:
            raise ValueError(f"Original goal subject has no declared object/fixture: {subject}")
        root = max(matches, key=len)
        if root not in roots:
            roots.append(root)
    related = list(roots)
    for goal in goals:
        for argument in goal[2:]:
            matches = [instance for instance in instances
                       if argument == instance or argument.startswith(instance + "_")]
            if matches:
                root = max(matches, key=len)
                if root not in related:
                    related.append(root)
    return {"task_suite_name": suite_name, "task_id": task_id, "task_goal": goals,
            "goal_instances": subjects, "tracking_instances": roots,
            "related_instances": related,
            "movable_goal_instances": [root for root in roots if root in objects],
            "goal_instance": roots[0] if len(roots) == 1 else None,
            "phase_mode": "spatial_bowl_motion" if suite_name == "libero_spatial"
                          else "native_goal_predicates_object_motion_and_articulation",
            "benchmark_horizon": episode_horizon(suite_name),
            "max_policy_steps": episode_horizon(suite_name),
            "horizon_source": "preserved_tex3d_spatial_protocol" if suite_name == "libero_spatial"
                              else "frozen_openvla_run_libero_eval"}


class NativeTaskObserver:
    """Read native predicate truth, subject positions and articulated qpos.

    LIBERO's stove predicate updates Python visualization bookkeeping. Restore
    that bookkeeping after querying, so sampling cannot alter the next step.
    Predicate truth is a sampling label; episode success remains env.step done.
    """
    def __init__(self, env, metadata):
        self.env, self.metadata = env, metadata
        self.domain = env.env
        self.model, self.data = env.sim.model._model, env.sim.data._data
        # Destination articulations matter even when BDDL only asks In(bowl, drawer).
        names = list(metadata["tracking_instances"])
        names.extend(name for name in metadata["related_instances"]
                     if name not in names and name in self.domain.obj_body_id)
        self.body_ids = {name: self.domain.obj_body_id[name] for name in names}
        self.joints = []
        for jid in range(self.model.njnt):
            kind = int(self.model.jnt_type[jid])
            if kind not in (2, 3):  # MuJoCo slide / hinge; exclude robot and free joints.
                continue
            body = int(self.model.jnt_bodyid[jid])
            ancestors = set()
            while body:
                ancestors.add(body)
                body = int(self.model.body_parentid[body])
            if ancestors.intersection(self.body_ids.values()):
                name = self.model.joint(jid).name
                self.joints.append((name, int(self.model.jnt_qposadr[jid]), kind))

    def read(self):
        properties = [(obj.object_properties, deepcopy(obj.object_properties))
                      for objects in (self.domain.objects_dict, self.domain.fixtures_dict)
                      for obj in objects.values() if hasattr(obj, "object_properties")]
        try:
            predicates = [bool(self.domain._eval_predicate(goal)) for goal in self.metadata["task_goal"]]
        finally:
            for current, previous in properties:
                current.clear()
                current.update(previous)
        return {"goal_predicates": predicates,
                "task_object_positions": {name: self.data.xpos[bid].copy().tolist()
                                          for name, bid in self.body_ids.items()},
                "task_joint_positions": {name: float(self.data.qpos[address])
                                         for name, address, _ in self.joints},
                "task_joint_types": {name: "slide" if kind == 2 else "hinge"
                                     for name, _, kind in self.joints}}
