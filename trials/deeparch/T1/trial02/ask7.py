import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    goal, feats = None, []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            if goal is None:
                goal = i
            continue
        feats.append(i)
    return goal, feats


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return None


def build_features(rows, feats):
    cols = []
    for j in feats:
        vals = [to_float(r[j]) if j < len(r) else None for r in rows]
        known = [v for v in vals if v is not None]
        if not known:
            cols.append([0.0] * len(rows))
            continue
        mean = sum(known) / len(known)
        lo, hi = min(known), max(known)
        span = (hi - lo) or 1.0
        cols.append([((v if v is not None else mean) - lo) / span for v in vals])
    return [[c[i] for c in cols] for i in range(len(rows))]


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def select(rows, header, cand_idx, budget=12):
    goal, feats = roles(header)
    X = build_features(rows, feats)
    maximise = header[goal].endswith("+")

    def look(i):
        v = to_float(rows[i][goal])
        if v is None:
            return None
        return -v if maximise else v

    cands = [i for i in cand_idx if to_float(rows[i][goal]) is not None]
    labelled = {}
    n_init = min(5, budget)
    # farthest-point initial design, starting from the point nearest the centre
    dim = len(feats)
    centre = [sum(X[i][k] for i in cands) / len(cands) for k in range(dim)]
    first = min(cands, key=lambda i: dist(X[i], centre))
    chosen = [first]
    while len(chosen) < n_init and len(chosen) < len(cands):
        best = max((i for i in cands if i not in chosen),
                   key=lambda i: min(dist(X[i], X[c]) for c in chosen))
        chosen.append(best)
    for i in chosen:
        labelled[i] = look(i)

    while len(labelled) < budget and len(labelled) < len(cands):
        ys = list(labelled.values())
        spread = (max(ys) - min(ys)) or 1.0
        bw = 0.3 * math.sqrt(max(dim, 1)) / 2 + 1e-9
        best_i, best_s = None, None
        for i in cands:
            if i in labelled:
                continue
            ws, num = 0.0, 0.0
            dmin = float("inf")
            for j, y in labelled.items():
                d = dist(X[i], X[j])
                dmin = min(dmin, d)
                w = math.exp(-(d / bw) ** 2)
                ws += w
                num += w * y
            if ws > 1e-12:
                pred = num / ws
            else:
                pred = sum(ys) / len(ys)
            score = pred - 0.8 * spread * min(dmin / bw, 2.0) * 0.5
            if best_s is None or score < best_s:
                best_i, best_s = i, score
        labelled[best_i] = look(best_i)
    return labelled, maximise, goal


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    if len(sys.argv) > 2:
        cand_idx = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                if t.isdigit() and int(t) < len(rows):
                    cand_idx.append(int(t))
    else:
        cand_idx = list(range(len(rows)))
    labelled, maximise, goal = select(rows, header, cand_idx)
    order = sorted(labelled, key=lambda i: labelled[i])
    print("Twelve runs to buy (cheapest known bill first), column %s:" % header[goal])
    for i in order:
        v = labelled[i]
        print("  row %d: bill %s" % (i, -v if maximise else v))
    print("Recommended cheapest setup: row %d" % order[0])
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": order}))


if __name__ == "__main__":
    main()
