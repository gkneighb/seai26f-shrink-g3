import sys
import json

from ask1 import load, num, pct_ranks, score_rows

GOALS = ["Is_LM+", "Is_FE+"]
K = 15


def feature_columns(header):
    cols = []
    for i, h in enumerate(header):
        if h in GOALS or not h:
            continue
        if h[0].isupper() and not h.endswith("X"):
            cols.append(i)
    return cols


def build_features(header, rows, cols):
    feats = [[0.0] * len(cols) for _ in rows]
    for j, c in enumerate(cols):
        vals = [num(r[c]) if c < len(r) else None for r in rows]
        pr = pct_ranks(vals)
        for i, p in enumerate(pr):
            feats[i][j] = p
    return feats


def guess(path):
    header, rows = load(path)
    col = {h: i for i, h in enumerate(header)}
    gidx = [col[g] for g in GOALS if g in col]
    gnames = [g for g in GOALS if g in col]

    def goal_vals(r):
        return [num(r[i]) if i < len(r) else None for i in gidx]

    labeled, unlabeled = [], []
    for k, r in enumerate(rows):
        gv = goal_vals(r)
        if all(v is None for v in gv):
            unlabeled.append(k)
        elif all(v is not None for v in gv):
            labeled.append(k)

    cols = feature_columns(header)
    feats = build_features(header, rows, cols)
    try:
        _, h, _, _ = score_rows(header, rows)
    except Exception:
        h = [0.5] * len(rows)

    guesses = {}
    for u in unlabeled:
        fu = feats[u]
        entry = {}
        if labeled:
            dists = []
            for l in labeled:
                fl = feats[l]
                d = sum(abs(a - b) for a, b in zip(fu, fl))
                dists.append((d, l))
            dists.sort()
            near = dists[:K]
            for g, gi in zip(gnames, gidx):
                wsum = 0.0
                pos = 0.0
                for d, l in near:
                    w = 1.0 / (d + 1e-6)
                    wsum += w
                    pos += w * (num(rows[l][gi]) or 0.0)
                p = pos / wsum if wsum else 0.0
                entry[g] = 1 if p >= 0.5 else 0
        else:
            for g in gnames:
                entry[g] = 1 if h[u] > 0.6 else 0
        guesses[str(u)] = entry
    return guesses


def main():
    path = sys.argv[1]
    guesses = guess(path)
    print("Guesses for new methods (1 = has the smell):")
    for k, e in guesses.items():
        lm = e.get("Is_LM+")
        fe = e.get("Is_FE+")
        if lm and fe:
            verdict = "both long method and feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {k}: {verdict}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
