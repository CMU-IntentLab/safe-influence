"""Closest points between two line segments in the plane."""

import numpy as np


def _closest_on_segment(p, a, b):
    """Returns the point of segment (a, b) closest to p, and its distance."""
    ab = b - a
    t = ab.dot(p - a) / ab.dot(ab)
    if t <= 0.0:
        q = a
    elif t >= 1.0:
        q = b
    else:
        q = a + t * ab
    d = p - q
    return q, np.sqrt(d.dot(d))


def dist_between_segments(a0, a1, b0, b1):
    """
    Finds the closest points of segments (a0, a1) and (b0, b1).

    Points are 3D arrays with z = 0. Returns the closest point on each segment
    and the distance between them.
    """
    u, v, w = a1 - a0, b1 - b0, b0 - a0
    denom = u[0] * v[1] - u[1] * v[0]
    if denom != 0.0:
        s = (w[0] * v[1] - w[1] * v[0]) / denom
        t = (w[0] * u[1] - w[1] * u[0]) / denom
        if 0.0 <= s <= 1.0 and 0.0 <= t <= 1.0:  # the segments cross
            return a0 + s * u, b0 + t * v, 0.0

    # Otherwise at least one of the closest points is an endpoint.
    best = None
    for p in (a0, a1):
        q, d = _closest_on_segment(p, b0, b1)
        if best is None or d < best[2]:
            best = (p, q, d)
    for p in (b0, b1):
        q, d = _closest_on_segment(p, a0, a1)
        if d < best[2]:
            best = (q, p, d)
    return best
