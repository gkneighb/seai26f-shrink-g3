import sys
import json

from ask1 import load, goal_columns


def is_missing(x):
    x = x.strip()
    return x == "" or x == "?"


def feature_columns(header, goals):
    gi = {g[0] for g in goals}
    cols = []
    for i, h in enumerate(header):
        if i in gi or h.endswith("X"):
            continue
        cols.append((i, h[:1].isupper()))
    return cols


def cell(r, i):
    return r[i].strip() if i < len(r) else "?"


def parse_features(rows, feats):
    parsed = []
    for r in rows:
        p = []
        for i, numeric in feats:
            x = cell(r, i)
            if is_missing(x):
                p.append(None)
            elif numeric:
                try:
                    p.append(float(x))
                except ValueError:
                    p.append(None)
            else:
                p.append(x)
        parsed.append(p)
    return parsed


def goal_values(r, goals):
    out = []
    for i, _, _ in goals:
        x = cell(r, i)
        if is_missing(x):
            out.append(None)
            continue
        try:
            out.append(float(x))
        except ValueError:
            out.append(None)
    return out


def distance(a, b, feats, lo, hi):
    tot = 0.0
    cnt = 0
    for j, (_, numeric) in enumerate(feats):
        x, y = a[j], b[j]
        if x is None or y is None:
            d = 1.0
        elif numeric:
            span = hi[j] - lo[j]
            d = abs(x - y) / span if span else 0.0
        else:
            d = 0.0 if x == y else 1.0
        tot += d * d
        cnt += 1
    return (tot / cnt) ** 0.5 if cnt else 0.0


def predict(header, rows, k=5):
    goals = goal_columns(header)
    feats = feature_columns(header, goals)
    parsed = parse_features(rows, feats)
    gvals = [goal_values(r, goals) for r in rows]
    lo, hi = [], []
    for j, (_, numeric) in enumerate(feats):
        if numeric:
            v = [p[j] for p in parsed if p[j] is not None]
            lo.append(min(v) if v else 0.0)
            hi.append(max(v) if v else 0.0)
        else:
            lo.append(0.0)
            hi.append(0.0)
    unknown = [n for n, g in enumerate(gvals) if all(x is None for x in g)]
    known = [n for n, g in enumerate(gvals) if any(x is not None for x in g)]
    guesses = {}
    for n in unknown:
        dists = sorted((distance(parsed[n], parsed[m], feats, lo, hi), m)
                       for m in known)
        guess = {}
        for j, (_, name, _) in enumerate(goals):
            nb = [(d, m) for d, m in dists if gvals[m][j] is not None][:k]
            if not nb:
                continue
            ws = [1.0 / (d + 0.01) for d, _ in nb]
            val = sum(w * gvals[m][j] for w, (_, m) in zip(ws, nb)) / sum(ws)
            guess[name] = round(val, 4)
        guesses[str(n)] = guess
    return guesses


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    guesses = predict(header, rows)
    print("Guesses for uncosted plans (distance-weighted average of the 5 "
          "most similar costed plans):")
    for n, g in guesses.items():
        print(f"row {n}: " + ", ".join(f"{k}={v}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
