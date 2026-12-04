from __future__ import annotations
"""
analytic.py — Closed-form (arc-integral) areas for the circle model (paper Appendix B).

lens_area(r1, r2, d)       area of the intersection of two discs
intersection_area(xs, ys, rs)   area of the intersection of n discs (n = 2, 3, 4) from the
                           boundary arcs, by Green's theorem; the grid integral in geometry.py
                           is the numerical check of this function.
"""
import math
import numpy as np


def lens_area(r1, r2, d):
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a1 = math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    a2 = math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    return (r1 * r1 * (a1 - math.sin(2 * a1) / 2) + r2 * r2 * (a2 - math.sin(2 * a2) / 2))


def _circle_hits(c1, c2):
    (x1, y1, r1), (x2, y2, r2) = c1, c2
    d = math.hypot(x2 - x1, y2 - y1)
    if d == 0 or d >= r1 + r2 or d <= abs(r1 - r2):
        return []
    a = (d * d + r1 * r1 - r2 * r2) / (2 * d)
    h = math.sqrt(max(r1 * r1 - a * a, 0))
    mx, my = x1 + a * (x2 - x1) / d, y1 + a * (y2 - y1) / d
    ox, oy = -h * (y2 - y1) / d, h * (x2 - x1) / d
    return [(mx + ox, my + oy), (mx - ox, my - oy)]


def intersection_area(xs, ys, rs, eps=1e-9):
    n = len(rs)
    C = [(xs[i], ys[i], rs[i]) for i in range(n)]
    inside = lambda p, k: math.hypot(p[0] - C[k][0], p[1] - C[k][1]) <= C[k][2] + eps
    area = 0.0
    any_arc = False
    for i in range(n):
        cx, cy, r = C[i]
        angs = [0.0]
        for j in range(n):
            if j == i:
                continue
            for p in _circle_hits(C[i], C[j]):
                angs.append(math.atan2(p[1] - cy, p[0] - cx) % (2 * math.pi))
        angs = sorted(set(angs)) + [2 * math.pi]
        for a, b in zip(angs[:-1], angs[1:]):
            if b - a < 1e-12:
                continue
            m = (a + b) / 2
            pm = (cx + r * math.cos(m), cy + r * math.sin(m))
            if all(inside(pm, k) for k in range(n) if k != i):
                any_arc = True
                area += 0.5 * (r * r * (b - a) + cx * r * (math.sin(b) - math.sin(a))
                               - cy * r * (math.cos(b) - math.cos(a)))
    if any_arc:
        return area
    # no boundary arc: the intersection is empty or ... a disc contained in all others (then arcs exist), so empty
    return 0.0
