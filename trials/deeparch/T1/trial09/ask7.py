import csv
import json
import sys
import random


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def fnum(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def predict(feats, labelled, goals, gmean):
    n = len(feats[0])
    stats = [dict() for _ in range(n)]
    for i in labelled:
        g = goals[i]
        for j, v in enumerate(feats[i]):
            s = stats[j].setdefault(v, [0.0, 0])
            s[0] += g
            s[1] += 1
    preds = {}
    for i in range(len(feats)):
        if i in goals:
            continue
        p = gmean
        for j, v in enumerate(feats[i]):
            s = stats[j].get(v)
            if s:
                p += (s[0] / s[1] - gmean) * s[1] / (s[1] + 1.0)
        preds[i] = p
    return preds


def run(path, subset=None):
    header, rows = load(path)
    goal_idx = len(header) - 1
    feat_idx = [j for j, h in enumerate(header) if j != goal_idx and not h.endswith("X")]
    feats = [[row[j] for j in feat_idx] for row in rows]
    cand = list(range(len(rows)))
    if subset:
        cand = [i for i in subset if 0 <= i < len(rows)]
    budget = 12
    labelled = []
    goals = {}

    def look(i):
        labelled.append(i)
        g = fnum(rows[i][goal_idx])
        if g is not None:
            goals[i] = g

    # farthest-first initial design
    n_init = 5
    if cand:
        look(cand[0])
    while len(labelled) < min(n_init, len(cand)):
        best, bd = None, -1
        for i in cand:
            if i in labelled:
                continue
            d = min(sum(a != b for a, b in zip(feats[i], feats[k])) for k in labelled)
            if d > bd:
                best, bd = i, d
        look(best)

    while len(labelled) < min(budget, len(cand)):
        if goals:
            gmean = sum(goals.values()) / len(goals)
            preds = predict(feats, list(goals), goals, gmean)
        else:
            preds = {i: 0.0 for i in cand}
        opts = [(p, i) for i, p in preds.items() if i in cand and i not in labelled]
        if not opts:
            break
        opts.sort()
        look(opts[0][1])

    picks = sorted(goals, key=lambda i: goals[i])[:12]
    print("Looked at %d runs; recommended runs (cheapest first):" % len(labelled))
    for i in picks:
        print("row %d: bill %.4f" % (i, goals[i]))
    if picks:
        print("Cheapest known setup: row %d" % picks[0])
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    run(sys.argv[1], sub)
