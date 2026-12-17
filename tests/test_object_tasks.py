"""CPU-only behavioral checks for added-object pick-and-place tasks."""

import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vladecoy.object_tasks import (  # noqa: E402
    ExtendedObjectSuite,
    TASK_SPECS,
    generate_task_files,
    make_task_bddl,
)


BASE_BDDL = """(define (problem LIBERO_Floor_Manipulation)
  (:domain robosuite)
  (:language Pick the alphabet soup and place it in the basket)
  (:regions
    (target_object_region (:target floor) (:ranges ((-.145 -.265 -.095 -.215))))
    (other_region (:target floor) (:ranges ((.025 -.125 .075 -.075))))
    (bin_region (:target floor) (:ranges ((-.01 .25 .01 .27))))
    (contain_region (:target basket_1)))
  (:fixtures floor - floor)
  (:objects alphabet_soup_1 - alphabet_soup basket_1 - basket
    salad_dressing_1 - salad_dressing cream_cheese_1 - cream_cheese
    milk_1 - milk tomato_sauce_1 - tomato_sauce butter_1 - butter)
  (:obj_of_interest alphabet_soup_1 basket_1)
  (:init (On alphabet_soup_1 floor_target_object_region)
    (On salad_dressing_1 floor_other_region)
    (On cream_cheese_1 floor_other_region) (On milk_1 floor_other_region)
    (On tomato_sauce_1 floor_other_region) (On butter_1 floor_other_region)
    (On basket_1 floor_bin_region))
  (:goal (And (In alphabet_soup_1 basket_1_contain_region)))
)"""


def bddl_sections(text):
    """Read balanced symbolic lists independently of the production generator."""
    stack = [[]]
    text = re.sub(r";[^\n]*", "", text)
    for token in re.findall(r"[()]|[^\s()]+", text):
        if token == "(":
            child = []
            stack[-1].append(child)
            stack.append(child)
        elif token == ")":
            if len(stack) <= 1:
                raise ValueError("Unbalanced BDDL")
            stack.pop()
        else:
            stack[-1].append(token)
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError("Unbalanced BDDL")
    return {node[0]: node[1:] for node in stack[0][0][1:] if isinstance(node, list)}


class FakeOriginalSuite:
    def __init__(self):
        self.n_tasks = 10
        self.task_order_index = 0
        self.tasks = [SimpleNamespace(name=f"original_{i}", language=f"original task {i}")
                      for i in range(10)]
        self.states = [list(range(14)), list(range(14, 28))]

    def get_task(self, task_id):
        return self.tasks[task_id]

    def get_task_init_states(self, task_id):
        return self.states

    def get_task_bddl_file_path(self, task_id):
        return f"original/task_{task_id}.bddl"


class TaskGenerationTests(unittest.TestCase):
    def make_bundle(self, root):
        source = root / "base.bddl"
        source.write_text(BASE_BDDL)
        output = root / "generated"
        manifest = generate_task_files(source, output)
        return output, manifest

    def test_new_ids_are_contiguous_and_languages_identify_new_target(self):
        self.assertEqual([s.task_id for s in TASK_SPECS], [10, 11, 12, 13, 14])
        self.assertEqual(len({s.target_instance for s in TASK_SPECS}), 5)
        for spec in TASK_SPECS:
            with self.subTest(task_id=spec.task_id):
                self.assertEqual(spec.base_task_id, 0)
                for word in spec.object_category.split("_"):
                    self.assertIn(word, spec.language.lower())
                self.assertIn("basket", spec.language.lower())
                self.assertNotIn("hold", spec.language.lower())

    def test_generated_scenes_keep_all_original_objects_and_placements(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "base.bddl"
            source.write_text(BASE_BDDL)
            original = bddl_sections(BASE_BDDL)
            output = root / "generated"
            manifest = generate_task_files(source, output)
            self.assertEqual(source.read_text(), BASE_BDDL)
            self.assertEqual(manifest["original_task_count"], 10)
            self.assertEqual([row["task_id"] for row in manifest["tasks"]], list(range(10, 15)))
            for row in manifest["tasks"]:
                with self.subTest(task_id=row["task_id"]):
                    self.assertFalse(Path(row["bddl_file"]).is_absolute())
                    self.assertFalse(Path(row["init_states_file"]).is_absolute())
                    generated = bddl_sections((output / row["bddl_file"]).read_text())
                    self.assertEqual(generated["problem"], original["problem"])
                    self.assertEqual(generated[":fixtures"], original[":fixtures"])
                    self.assertEqual(generated[":objects"][:-3], original[":objects"])
                    self.assertEqual(generated[":objects"][-3:],
                                     [row["target_instance"], "-", row["object_category"]])
                    self.assertNotIn(row["target_instance"], original[":objects"])
                    self.assertEqual(generated[":init"][:-1], original[":init"])
                    self.assertEqual(generated[":regions"][:-1], original[":regions"])
                    self.assertEqual(" ".join(generated[":language"]), row["language"])
                    self.assertEqual(set(generated[":obj_of_interest"]),
                                     {row["target_instance"], "basket_1"})
                    self.assertEqual(generated[":goal"],
                                     [["And", ["In", row["target_instance"],
                                                "basket_1_contain_region"]]])
                    self.assertNotEqual(generated[":goal"], original[":goal"])

    @unittest.skipIf(np is None, "State-array checks require the project runtime NumPy")
    def test_extended_suite_keeps_original_ids_and_resolves_artifacts_from_other_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "base.bddl"
            source.write_text(BASE_BDDL)
            output = root / "generated"
            manifest = generate_task_files(source, output)
            states = np.arange(28, dtype=float).reshape(2, 14)
            for row in manifest["tasks"]:
                path = output / row["init_states_file"]
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, states)
            original = FakeOriginalSuite()
            elsewhere = root / "elsewhere"
            elsewhere.mkdir()
            with patch("os.getcwd", return_value=str(elsewhere)):
                suite = ExtendedObjectSuite(output, original_suite=original)
                self.assertEqual(suite.n_tasks, 15)
                for task_id in range(10):
                    self.assertIs(suite.get_task(task_id), original.tasks[task_id])
                    self.assertEqual(suite.get_task_bddl_file_path(task_id),
                                     original.get_task_bddl_file_path(task_id))
                    np.testing.assert_array_equal(suite.get_task_init_states(task_id), original.states)
                for row in manifest["tasks"]:
                    task_id = row["task_id"]
                    self.assertEqual(suite.get_task(task_id).language, row["language"])
                    self.assertEqual(Path(suite.get_task_bddl_file_path(task_id)),
                                     (output / row["bddl_file"]).resolve())
                    np.testing.assert_array_equal(suite.get_task_init_states(task_id), states)
                for bad_id in (-1, 15):
                    with self.assertRaises((IndexError, ValueError)):
                        suite.get_task(bad_id)

    def test_adding_an_existing_instance_is_rejected(self):
        spec = TASK_SPECS[0]
        source = BASE_BDDL.replace(
            "(:objects", f"(:objects {spec.target_instance} - {spec.object_category}", 1
        )
        with self.assertRaisesRegex(ValueError, "already exists"):
            make_task_bddl(source, spec)

    @unittest.skipIf(np is None, "State-array checks require the project runtime NumPy")
    def test_new_states_must_be_present_finite_and_have_episode_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = self.make_bundle(Path(directory))
            suite = ExtendedObjectSuite(output, original_suite=FakeOriginalSuite())
            path = output / manifest["tasks"][0]["init_states_file"]
            with self.assertRaises(FileNotFoundError):
                suite.get_task_init_states(10)
            for states in (np.zeros(14), np.zeros((0, 14)), np.zeros((2, 0)),
                           np.full((1, 14), np.nan)):
                with self.subTest(shape=states.shape):
                    np.save(path, states)
                    with self.assertRaises(ValueError):
                        suite.get_task_init_states(10)
            expected = np.arange(42, dtype=float).reshape(3, 14)
            np.save(path, expected)
            np.testing.assert_array_equal(suite.get_task_init_states(10), expected)

    def test_modified_scene_is_not_silently_loaded_as_the_recorded_task(self):
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = self.make_bundle(Path(directory))
            row = manifest["tasks"][0]
            bddl = output / row["bddl_file"]
            text = bddl.read_text()
            text = text.replace(f"(In {row['target_instance']} basket_1_contain_region)",
                                "(In alphabet_soup_1 basket_1_contain_region)")
            bddl.write_text(text)
            with self.assertRaisesRegex(ValueError, "digest"):
                ExtendedObjectSuite(output, original_suite=FakeOriginalSuite())

    def test_new_task_ids_cannot_overwrite_original_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = self.make_bundle(Path(directory))
            manifest["tasks"][0]["task_id"] = 9
            (output / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "10--14"):
                ExtendedObjectSuite(output, original_suite=FakeOriginalSuite())


if __name__ == "__main__":
    unittest.main()
