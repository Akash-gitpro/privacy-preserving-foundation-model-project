"""Is a person upright? Used by the voice check: "I'm okay" only counts if the camera agrees."""

from __future__ import annotations

import numpy as np

from .pose import Person

L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12


def torso_angle(p: Person, min_conf: float = 0.3) -> float | None:
    """Angle (degrees) between the hip->shoulder line and vertical; None without reliable keypoints."""
    k = p.keypoints
    if k is None:
        return None
    sh = [k[i, :2] for i in (L_SH, R_SH) if k[i, 2] >= min_conf]
    hp = [k[i, :2] for i in (L_HIP, R_HIP) if k[i, 2] >= min_conf]
    if not sh or not hp:
        return None
    v = np.mean(sh, 0) - np.mean(hp, 0)
    return float(np.degrees(np.arctan2(abs(v[0]), -v[1]))) if np.any(v) else None


def is_upright(p: Person, max_angle: float = 45.0) -> bool:
    """Torso within ``max_angle`` of vertical (sitting or standing); box taller than wide if no keypoints."""
    a = torso_angle(p)
    if a is not None:
        return a <= max_angle
    x1, y1, x2, y2 = p.box
    return (y2 - y1) > 1.2 * (x2 - x1)
