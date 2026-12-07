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
    """Area of the intersection of n discs (n >= 1) from the boundary arcs (Green's theorem).

    Degenerate configurations are resolved before the arcs are summed, with tolerance
    eps * max(r):
      * a pair that is disjoint or externally tangent (d >= r_i + r_j) gives area 0;
      * a disc that contains another disc (internal tangency, containment, or an
        identical disc) is redundant for the intersection and is dropped (of two identical
        discs the one with the larger index), so a shared boundary is integrated only once.
    The remaining discs cross pairwise properly, and the arc test is unambiguous.
    """
    n = len(rs)
    C = [(float(xs[i]), float(ys[i]), float(rs[i])) for i in range(n)]
    tol = eps * max(c[2] for c in C)
    dist = lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1])
    for i in range(n):
        for j in range(i + 1, n):
            if dist(C[i], C[j]) >= C[i][2] + C[j][2] - tol:
                return 0.0
    keep = []
    for j in range(n):
        redundant = False
        for i in range(n):
            if i == j:
                continue
            i_in_j = dist(C[i], C[j]) + C[i][2] <= C[j][2] + tol
            j_in_i = dist(C[i], C[j]) + C[j][2] <= C[i][2] + tol
            if i_in_j and (not j_in_i or i < j):
                redundant = True
                break
        if not redundant:
            keep.append(C[j])
    C = keep
    n = len(C)
    if n == 1:
        return math.pi * C[0][2] ** 2
    inside = lambda p, k: math.hypot(p[0] - C[k][0], p[1] - C[k][1]) <= C[k][2] + tol
    area = 0.0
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
                area += 0.5 * (r * r * (b - a) + cx * r * (math.sin(b) - math.sin(a))
                               - cy * r * (math.cos(b) - math.cos(a)))
    return area
