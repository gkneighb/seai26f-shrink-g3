import sys
import json
import math

from ask1 import load, num


def prepare(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    return goals, feats


def goal_vals(row, goals):
    out = []
    for g in goals:
        if g >= len(row) or row[g].strip() == "?":
            out.append(None)
        else:
            out.append(num(row[g]))
    return out


def build_vectors(rows, feats):
    stats = {}
    for i in feats:
        vals = [num(r[i]) for r in rows if i < len(r)]
        vals = [v for v in vals if v is not None]
        if vals:
            stats[i] = (min(vals), max(vals))
    use = [i for i in feats if i in stats and stats[i][1] > stats[i][0]]
    vecs = []
    for r in rows:
        v = []
        for i in use:
            x = num(r[i]) if i < len(r) else None
            lo, hi = stats[i]
            v.append(0.0 if x is None else (x - lo) / (hi - lo))
        vecs.append(v)
    return vecs


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def predict(train, vec, ngoals, k=7):
    # train: list of (vector, goalvalues)
    ds = sorted(((dist(vec, tv), tg) for tv, tg in train), key=lambda t: t[0])[:k]
    res = []
    for j in range(ngoals):
        num_w = 0.0
        tot = 0.0
        for d, tg in ds:
            w = 1.0 / (d + 1e-6)
            tot += w
            num_w += w * (tg[j] or 0)
        p = num_w / tot if tot else 0.0
        res.append(1 if p >= 0.5 else 0)
    return res


def main():
    header, rows = load(sys.argv[1])
    goals, feats = prepare(header, rows)
    vecs = build_vectors(rows, feats)
    gv = [goal_vals(r, goals) for r in rows]

    train = [(vecs[n], gv[n]) for n in range(len(rows))
             if all(x is not None for x in gv[n])]
    if len(sys.argv) > 2:
        targets = []
        for a in sys.argv[2:]:
            try:
                n = int(a)
            except ValueError:
                continue
            if 0 <= n < len(rows):
                targets.append(n)
    else:
        targets = [n for n in range(len(rows))
                   if all(x is None for x in gv[n])]

    guesses = {}
    print("Guesses for new methods (1 = likely has the smell; "
          "Is_LM+ = long method, Is_FE+ = feature envy):")
    for n in targets:
        if train:
            p = predict(train, vecs[n], len(goals))
        else:
            p = [0] * len(goals)
        guesses[str(n)] = {header[g]: p[j] for j, g in enumerate(goals)}
        lm = guesses[str(n)].get("Is_LM+", 0)
        fe = guesses[str(n)].get("Is_FE+", 0)
        verdict = ("both" if lm and fe else "long method" if lm
                   else "feature envy" if fe else "neither")
        print(f"row {n}: {verdict}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
