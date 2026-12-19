"""Coverage and weighting invariants for OFT full-phase sampling."""

import unittest

from scripts.oft_phase_sampling import (GoalMotionTracker, PhaseBalancedSchedule, annotate_keyframes,
                                        is_control_event, normalized_keyframe_weights,
                                        pool_event_weights, pool_keyframe_weights,
                                        select_full_phase_frames)


class OFTFullPhaseSamplingTests(unittest.TestCase):
    def test_selected_frames_cover_full_trajectory_and_gripper_events(self):
        frames = [{"state_id": 0, "step": step} for step in range(0, 100, 5)]
        events = [(step, -1 if step < 35 or step >= 75 else 1)
                  for step in range(0, 100, 5)]
        switches = annotate_keyframes(frames, events, policy_steps=100, action_horizon=5,
                                      task_events=[(50, "goal_lift_started")])
        selected = select_full_phase_frames(frames, cap=8, policy_steps=100, bins=4)
        self.assertEqual(switches, [35, 75])
        self.assertEqual({frame["phase"] for frame in selected}, {0, 1, 2, 3})
        self.assertTrue({35, 50, 75}.issubset({frame["step"] for frame in selected}))
        self.assertTrue(all(frame["keyframe"] for frame in selected
                            if frame["step"] in (35, 50, 75)))

    def test_keyframe_weight_is_relative_and_preserves_batch_scale(self):
        frames = [{"keyframe": False}, {"keyframe": True},
                  {"keyframe": False}, {"keyframe": False}]
        weights = normalized_keyframe_weights(frames, 3.0)
        self.assertAlmostEqual(sum(weights), len(frames))
        self.assertAlmostEqual(weights[1] / weights[0], 3.0)
        self.assertEqual(normalized_keyframe_weights(frames, 1.0), [1.0] * 4)

    def test_pool_weight_preserves_emphasis_in_homogeneous_batches(self):
        key = pool_keyframe_weights([{"keyframe": True}] * 4, 5.0, 0.5)
        plain = pool_keyframe_weights([{"keyframe": False}] * 4, 5.0, 0.5)
        self.assertAlmostEqual(key[0] / plain[0], 5.0)
        self.assertAlmostEqual((key[0] + plain[0]) / 2, 1.0)

    def test_pool_event_weight_keeps_grasp_emphasis_across_batches(self):
        pool = [{"keyframe": False, "keyframe_kinds": []},
                {"keyframe": True, "keyframe_kinds": ["both_cameras_visible"]},
                {"keyframe": True, "keyframe_kinds": ["gripper_command_change"]},
                {"keyframe": True, "keyframe_kinds": ["bowl:lift_started"]}]
        self.assertFalse(is_control_event(pool[1]))
        self.assertTrue(is_control_event(pool[2]))
        self.assertTrue(is_control_event(pool[3]))
        weights = pool_event_weights(pool, pool, 5.0, 4.0)
        self.assertAlmostEqual(sum(weights) / len(weights), 1.0)
        self.assertAlmostEqual(weights[1] / weights[0], 5.0)
        self.assertAlmostEqual(weights[2] / weights[1], 4.0)
        self.assertEqual(pool_event_weights([pool[2]] * 2, pool, 5.0, 4.0),
                         [weights[2]] * 2)

    def test_schedule_visits_every_phase_per_state_before_repeating(self):
        frames = [{"state_id": state, "phase": phase, "step": phase * 10}
                  for state in (0, 1) for phase in range(4)]
        schedule = PhaseBalancedSchedule(frames)
        sample = schedule.choose(8)
        for state in (0, 1):
            self.assertEqual({row["phase"] for row in sample if row["state_id"] == state},
                             {0, 1, 2, 3})

    def test_goal_motion_events_mark_movement_lift_descent_and_return(self):
        tracker = GoalMotionTracker({"bowl": (0.0, 0.0, 0.0)})
        sequence = [(0, (0.0, 0.0, 0.0)), (10, (0.006, 0.0, 0.0)),
                    (20, (0.006, 0.0, 0.03)), (30, (0.006, 0.0, 0.06)),
                    (40, (0.006, 0.0, 0.03)), (50, (0.006, 0.0, 0.005))]
        events = [event for step, position in sequence
                  for event in tracker.observe(step, {"bowl": position})]
        self.assertEqual(events, [(10, "bowl:motion_started"), (20, "bowl:lift_started"),
                                  (40, "bowl:descent_started"),
                                  (50, "bowl:returned_low_after_lift")])


if __name__ == "__main__":
    unittest.main()
