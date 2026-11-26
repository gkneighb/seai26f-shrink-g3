import sys
import math

from ask1 import load, num

GOALS = ["Is_LM+", "Is_FE+"]


def feature_columns(header):
    return [i for i, h in enumerate(header)
            if h and h[0].isupper() and h not in GOALS and not h.endswith("X")]


def is_missing(v):
    return v is None or v.strip() == "" or v.strip() == "?"


def build(header, rows):
    col = {h: i for i, h in enumerate(header)}
    gi = [col[g] for g in GOALS if g in col]
    feats = feature_columns(header)
    train, targets = [], []
    for r, row in enumerate(rows):
        gv = [row[i] if i < len(row) else "?" for i in gi]
        if all(is_missing(v) for v in gv):
            targets.append(r)
        elif all(num(v) is not None for v in gv):
            train.append(r)
    return col, feats, train, targets


def guess(header, rows):
    col, feats, train, targets = build(header, rows)

    def val(r, i):
        return num(rows[r][i]) if i < len(rows[r]) else None

    stats = {}
    for i in feats:
        vs = [val(r, i) for r in train]
        vs = [v for v in vs if v is not None]
        if not vs:
            stats[i] = (0.0, 1.0)
            continue
        m = sum(vs) / len(vs)
        sd = math.sqrt(sum((v - m) ** 2 for v in vs) / len(vs)) or 1.0
        stats[i] = (m, sd)

    def vec(r):
        out = []
        for i in feats:
            v = val(r, i)
            m, sd = stats[i]
            out.append(0.0 if v is None else (v - m) / sd)
        return out

    tvecs = [(r, vec(r)) for r in train]
    labels = {g: col[g] for g in GOALS if g in col}
    base = {}
    for g, gi in labels.items():
        ys = [num(rows[r][gi]) for r in train]
        base[g] = sum(ys) / len(ys) if ys else 0.0

    k = 7
    result = {}
    for r in targets:
        v = vec(r)
        dists = []
        for tr, tv in tvecs:
            d = math.sqrt(sum((a - b) ** 2 for a, b in zip(v, tv)))
            dists.append((d, tr))
        dists.sort()
        near = dists[:k]
        res = {}
        for g, gi in labels.items():
            if not near:
                p = base[g]
            else:
                w = [1.0 / (d + 1e-6) for d, _ in near]
                p = sum(wi * num(rows[tr][gi]) for wi, (_, tr) in zip(w, near)) / sum(w)
            res[g] = 1 if p >= 0.5 else 0
        result[r] = res
    return result


def main():
    import json
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    guesses = guess(header, rows)
    for r, g in guesses.items():
        lm, fe = g.get("Is_LM+", 0), g.get("Is_FE+", 0)
        if lm and fe:
            verdict = "both a long method and feature envy"
        elif lm:
            verdict = "a long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither smell"
        print(f"row {r}: guess {verdict} (LM={lm}, FE={fe})")
    if not guesses:
        print("No rows with unknown goals found.")
    print("RESULT " + json.dumps({"guesses": {str(r): g for r, g in guesses.items()}}))


if __name__ == "__main__":
    main()
