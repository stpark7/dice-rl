"""Instance-local success overrides for DexJoCo environments."""

import math
from types import MethodType


def _update_pinch_count(self):
    try:
        joint_pos = float(self._data.sensor("tongs_joint_0_pos").data)
    except Exception:
        return

    if joint_pos <= self._dice_tongs_close_threshold and self._pinch_in_progress:
        self._pinch_in_progress = False
        self._pinch_count += 1
    elif joint_pos >= self._dice_tongs_open_threshold and not self._pinch_in_progress:
        self._pinch_in_progress = True


def configure_pinch_tongs_thresholds(env, task_name, open_threshold, close_threshold):
    """Override only this instance's pinch counter; retain upstream lift/success checks."""
    if open_threshold is None and close_threshold is None:
        return
    if task_name != "pinch_tongs":
        raise ValueError("Pinch thresholds only apply to pinch_tongs")
    if open_threshold is None or close_threshold is None:
        raise ValueError("Both pinch_tongs thresholds must be configured together")
    open_threshold, close_threshold = float(open_threshold), float(close_threshold)
    if not (math.isfinite(open_threshold) and math.isfinite(close_threshold)):
        raise ValueError("Pinch thresholds must be finite")
    if close_threshold >= open_threshold:
        raise ValueError("pinch_tongs_close_threshold must be less than open threshold")
    base = getattr(env, "unwrapped", env)
    if not callable(getattr(base, "_update_pinch_count", None)):
        raise TypeError("The DexJoCo environment does not expose _update_pinch_count")
    base._dice_tongs_open_threshold = open_threshold
    base._dice_tongs_close_threshold = close_threshold
    base._update_pinch_count = MethodType(_update_pinch_count, base)
