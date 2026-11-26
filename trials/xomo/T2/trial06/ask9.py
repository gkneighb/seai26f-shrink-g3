import sys
import json
import math
import heapq

from ask1 import to_num
from ask2 import cell
from ask7 import build


def strange(path, k=5, top=5):
    header, rows, goals, dist = build(path)
    ng = len(goals)
    gv = {}
    for idx, r in enumerate(rows):
        v = [to_num(cell(r, i)) for i, _, _ in goals]
        if None not in v:
            gv[idx] = v
    ids = list(gv)
    if len(ids) < 3:
        return [], []
    sd = []
    for m in range(ng):
        vs = [gv[i][m] for i in ids]
        mu = sum(vs) / len(vs)
        s = math.sqrt(sum((x - mu) ** 2 for x in vs) / len(vs))
        sd.append(s or 1.0)
    res = []
    for i in ids:
        near = heapq.nsmallest(k, ((dist(i, j), j) for j in ids if j != i))
        ws = [1.0 / (d + 1e-3) for d, _ in near]
        tot = sum(ws)
        e = 0.0
        for m in range(ng):
            p = sum(w * gv[j][m] for w, (_, j) in zip(ws, near)) / tot
            e += ((gv[i][m] - p) / sd[m]) ** 2
        res.append((math.sqrt(e / ng), i))
    res.sort(key=lambda t: (-t[0], t[1]))
    return goals, res[:top]


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    goals, res = strange(sys.argv[1])
    print("Plans whose goal numbers least fit their inputs (each plan's goals compared")
    print("with those of its 5 most similar other plans; larger misfit = stranger):")
    print("row\tmisfit")
    for s, i in res:
        print("%d\t%.4f" % (i, s))
    print("RESULT " + json.dumps({"strange": [i for _, i in res]}))


if __name__ == "__main__":
    main()
