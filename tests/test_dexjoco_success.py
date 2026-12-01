"""Pinch threshold overrides without importing MuJoCo or DexJoCo."""

from types import SimpleNamespace
import unittest

from util.dexjoco_success import configure_pinch_tongs_thresholds


class FakeTongs:
    def __init__(self):
        self.q = 0
        self._pinch_in_progress = False
        self._pinch_count = 0
        self._data = SimpleNamespace(
            sensor=lambda name: SimpleNamespace(data=self.q)
        )

    def _update_pinch_count(self):
        if self.q <= -0.07 and self._pinch_in_progress:
            self._pinch_count += 1
            self._pinch_in_progress = False
        elif self.q >= 0.1:
            self._pinch_in_progress = True


class PinchThresholdTests(unittest.TestCase):
    def test_boundaries_and_three_cycles(self):
        env = FakeTongs()
        configure_pinch_tongs_thresholds(
            SimpleNamespace(unwrapped=env), "pinch_tongs", 0.05, -0.03
        )
        for cycle in range(3):
            for q in (-0.03, 0.049, -0.03):
                env.q = q
                env._update_pinch_count()
            self.assertEqual(env._pinch_count, cycle)
            env.q = 0.05
            env._update_pinch_count()
            for q in (0, -0.029):
                env.q = q
                env._update_pinch_count()
                self.assertEqual(env._pinch_count, cycle)
                self.assertTrue(env._pinch_in_progress)
            env.q = -0.03
            env._update_pinch_count()
            self.assertEqual(env._pinch_count, cycle + 1)
            self.assertFalse(env._pinch_in_progress)

    def test_other_instances_and_defaults_keep_upstream_thresholds(self):
        relaxed, original = FakeTongs(), FakeTongs()
        configure_pinch_tongs_thresholds(relaxed, "pinch_tongs", 0.05, -0.03)
        configure_pinch_tongs_thresholds(original, "pinch_tongs", None, None)
        for env in (relaxed, original):
            for q in (0.05, -0.03):
                env.q = q
                env._update_pinch_count()
        self.assertEqual(relaxed._pinch_count, 1)
        self.assertEqual(original._pinch_count, 0)
        for q in (0.1, -0.07):
            original.q = q
            original._update_pinch_count()
        self.assertEqual(original._pinch_count, 1)

    def test_invalid_thresholds_fail(self):
        for task, opened, closed in (
            ("pick_bucket", .05, -.03),
            ("pinch_tongs", None, -.03),
            ("pinch_tongs", .05, None),
            ("pinch_tongs", .05, .05),
            ("pinch_tongs", .05, .06),
            ("pinch_tongs", float("nan"), -.03),
            ("pinch_tongs", .05, float("-inf")),
        ):
            with self.subTest(task=task, opened=opened, closed=closed):
                with self.assertRaises(ValueError):
                    configure_pinch_tongs_thresholds(FakeTongs(), task, opened, closed)


if __name__ == "__main__":
    unittest.main()
