"""stats.py: the course's `same`, ported line for line from ezr.lua
(txt/seai26f, src/ezr-lua/ezr.lua, "statistics"). Three cheap tests; two
samples are the same only when all three agree. Sorted lists in.

Kept apart from machine/ so the instrument never counts toward the
ladder. Used to compare treatments (harness/aggregate.py) and as the truth
for certify (harness/score.py).
"""
from math import sqrt

TINY = 1e-32


def cohen(xs, ys):
    "Mean gap, in pooled-sd units."
    n, m = len(xs), len(ys)
    mx, my = sum(xs) / n, sum(ys) / m
    vx = sum((x - mx) ** 2 for x in xs) / max(1, n - 1)
    vy = sum((y - my) ** 2 for y in ys) / max(1, m - 1)
    sd = sqrt(((n - 1) * vx + (m - 1) * vy) / (n + m - 2))
    return abs(mx - my) / (sd + TINY)


def ks(xs, ys):
    "Max cdf gap, in critical units. Walks both cdfs, one distinct value at a time."
    nx, ny = len(xs), len(ys)
    d = p = q = 0
    while p < nx and q < ny:
        v = min(xs[p], ys[q])
        while p < nx and xs[p] == v: p += 1
        while q < ny and ys[q] == v: q += 1
        d = max(d, abs(p / nx - q / ny))
    return d / ((nx + ny) / (nx * ny)) ** 0.5


def cliffs(xs, ys):
    "Rank imbalance, 0..1. j and k (ys below, ys at-or-below x) only ever advance."
    gt = lt = j = k = 0
    for x in xs:
        while j < len(ys) and ys[j] < x: j += 1; k = j
        while k < len(ys) and ys[k] == x: k += 1
        gt += j
        lt += len(ys) - k
    return abs(gt - lt) / (len(xs) * len(ys))


def same(xsort, ysort, Cohen=.35, Ks=1.36, Cliffs=.195):
    "All three tests must agree before two samples count as the same."
    return (cohen(xsort, ysort) <= Cohen
            and cliffs(xsort, ysort) <= Cliffs
            and ks(xsort, ysort) <= Ks)


if __name__ == "__main__":
    import random
    random.seed(1)
    a = sorted(random.gauss(10, 1) for _ in range(30))
    b = sorted(random.gauss(10, 1) for _ in range(30))
    c = sorted(random.gauss(12, 1) for _ in range(30))
    print("same(a,b)", same(a, b), "same(a,c)", same(a, c))
    assert same(a, b) and not same(a, c)
