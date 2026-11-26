import sys
import json

from ask1 import load, num, GOALS


def to_num(v):
    x = num(v)
    if x is not None:
        return x
    s = str(v).strip().lower()
    if s == "true":
        return 1.0
    if s == "false":
        return 0.0
    return None


def is_missing(v):
    return v is None or str(v).strip() == "?" or str(v).strip() == ""


def split_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    gidx = [idx[g] for g in GOALS if g in idx]
    labeled, unlabeled = [], []
    for k, r in enumerate(rows):
        vals = [r[j] if j < len(r) else "?" for j in gidx]
        if all(is_missing(v) for v in vals):
            unlabeled.append(k)
        elif all(to_num(v) is not None for v in vals):
            labeled.append(k)
    return idx, gidx, labeled, unlabeled


def build_features(header, rows, gidx):
    fidx = [i for i, h in enumerate(header)
            if i not in gidx and h and h[0].isupper() and not h.endswith("X")]
    data = {}
    for k, r in enumerate(rows):
        data[k] = [to_num(r[j]) if j < len(r) else None for j in fidx]
    ranges = []
    for c in range(len(fidx)):
        vals = [data[k][c] for k in data if data[k][c] is not None]
        if vals:
            ranges.append((min(vals), max(vals)))
        else:
            ranges.append((0.0, 0.0))
    norm = {}
    for k, v in data.items():
        out = []
        for c, x in enumerate(v):
            lo, hi = ranges[c]
            if x is None or hi <= lo:
                out.append(None if x is None else 0.0)
            else:
                out.append((x - lo) / (hi - lo))
        norm[k] = out
    return norm


def dist(a, b):
    s, n = 0.0, 0
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        s += (x - y) ** 2
        n += 1
    if n == 0:
        return 1e9
    return (s / n) ** 0.5


def predict(header, rows, k_nn=7):
    idx, gidx, labeled, unlabeled = split_rows(header, rows)
    norm = build_features(header, rows, gidx)
    goals = {}
    priors = []
    for j in gidx:
        vals = [to_num(rows[k][j]) for k in labeled]
        priors.append(sum(vals) / len(vals) if vals else 0.5)
    for u in unlabeled:
        neigh = sorted(((dist(norm[u], norm[l]), l) for l in labeled))[:k_nn]
        res = {}
        for gi, j in enumerate(gidx):
            if not neigh:
                res[header[j]] = priors[gi]
                continue
            wsum = 0.0
            tot = 0.0
            for d, l in neigh:
                w = 1.0 / (d + 0.05)
                wsum += w
                tot += w * to_num(rows[l][j])
            res[header[j]] = round(tot / wsum, 4)
        goals[str(u)] = res
    return goals


def label(p):
    return "yes" if p >= 0.5 else "no"


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    guesses = predict(header, rows)
    print("Guesses for new methods (estimated probability of each smell):")
    for k, g in guesses.items():
        lm = g.get("Is_LM+", 0.0)
        fe = g.get("Is_FE+", 0.0)
        if lm >= 0.5 and fe >= 0.5:
            verdict = "both long method and feature envy"
        elif lm >= 0.5:
            verdict = "long method"
        elif fe >= 0.5:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print("row %s: long method=%.2f (%s), feature envy=%.2f (%s) -> %s"
              % (k, lm, label(lm), fe, label(fe), verdict))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
