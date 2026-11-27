import sys
import json
import heapq
import math

from ask1 import load, goal_columns, to_num
from ask2 import input_columns, cell


def run(path, k=5, warm=10, q=0.25):
    header, rows = load(path)
    goals = goal_columns(header)
    ins = input_columns(header, goals)
    ng = len(goals)

    def parse(r):
        out = []
        for i, isnum in ins:
            c = cell(r, i)
            if c in ("?", ""):
                out.append(None)
            elif isnum:
                out.append(to_num(c))
            else:
                out.append(c)
        return out

    lo = [None] * len(ins)
    hi = [None] * len(ins)
    seen = []  # (inputs, goalvalues)
    glo = [None] * ng
    ghi = [None] * ng
    flagged = []

    def dist(a, b):
        d = 0.0
        for j, (_, isnum) in enumerate(ins):
            x, y = a[j], b[j]
            if x is None or y is None:
                d += 1.0
            elif isnum:
                span = (hi[j] - lo[j]) if lo[j] is not None else 0
                d += ((x - y) / span) ** 2 if span else 0.0
            else:
                d += 0.0 if x == y else 1.0
        return d

    def scores():
        res = []
        for _, gv in seen:
            s = 0.0
            for m, (_, _, sign) in enumerate(goals):
                span = ghi[m] - glo[m]
                n = (gv[m] - glo[m]) / span if span else 0.0
                if sign > 0:
                    n = 1 - n
                s += n * n
            res.append(math.sqrt(s / ng))
        return res

    for idx, r in enumerate(rows):
        x = parse(r)
        for j, (_, isnum) in enumerate(ins):
            if isnum and x[j] is not None:
                if lo[j] is None or x[j] < lo[j]:
                    lo[j] = x[j]
                if hi[j] is None or x[j] > hi[j]:
                    hi[j] = x[j]
        if len(seen) >= warm:
            sc = scores()
            srt = sorted(sc)
            thr = srt[max(0, int(len(srt) * q) - 1)]
            near = heapq.nsmallest(
                k, ((dist(x, s[0]), n) for n, s in enumerate(seen)))
            ws = [1.0 / (math.sqrt(d) + 1e-6) for d, _ in near]
            pred = sum(w * sc[n] for w, (_, n) in zip(ws, near)) / sum(ws)
            if pred <= thr:
                flagged.append(idx)
        gv = [to_num(cell(r, i)) for i, _, _ in goals]
        if all(v is not None for v in gv):
            seen.append((x, gv))
            for m, v in enumerate(gv):
                if glo[m] is None or v < glo[m]:
                    glo[m] = v
                if ghi[m] is None or v > ghi[m]:
                    ghi[m] = v
    return len(rows), flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    n, flagged = run(sys.argv[1])
    print("Screened %d arriving plans one at a time; each was judged from its inputs alone," % n)
    print("by comparing with the 5 most similar earlier plans and their outcomes.")
    print("Flagged %d plans as likely top-quarter: %s" % (len(flagged), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
