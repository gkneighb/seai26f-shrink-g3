import sys
import json

from ask1 import load, goal_indexes, to_num


def feature_indexes(header, goals):
    out = []
    for i, h in enumerate(header):
        if i in goals or h.endswith("X"):
            continue
        out.append(i)
    return out


def is_numeric_col(h):
    return h[:1].isupper()


def build_features(header, data, feats):
    cols = {}
    for i in feats:
        if is_numeric_col(header[i]):
            vals = [to_num(r[i]) for r in data if i < len(r)]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            lo, hi = min(vals), max(vals)
            cols[i] = ("n", lo, hi)
        else:
            cols[i] = ("s", 0, 0)
    return cols


def row_vec(row, cols):
    v = {}
    for i, (kind, lo, hi) in cols.items():
        if i >= len(row):
            continue
        s = row[i].strip()
        if s == "?" or s == "":
            continue
        if kind == "n":
            x = to_num(s)
            if x is None:
                continue
            v[i] = (x - lo) / (hi - lo) if hi > lo else 0.0
        else:
            v[i] = s
    return v


def dist(a, b):
    tot = 0.0
    n = 0
    for i, x in a.items():
        if i not in b:
            continue
        y = b[i]
        if isinstance(x, str) or isinstance(y, str):
            d = 0.0 if x == y else 1.0
        else:
            d = abs(x - y)
        tot += d * d
        n += 1
    if n == 0:
        return 1.0
    return (tot / n) ** 0.5


def goal_vals(row, goals):
    out = []
    for g in goals:
        out.append(to_num(row[g]) if g < len(row) else None)
    return out


def predict(header, data, k=5):
    goals = goal_indexes(header)
    train = []
    targets = []
    for n, r in enumerate(data):
        gv = goal_vals(r, goals)
        if all(x is None for x in gv):
            targets.append(n)
        elif all(x is not None for x in gv):
            train.append((n, gv))
    feats = feature_indexes(header, set(goals))
    cols = build_features(header, data, feats)
    tvecs = [(row_vec(data[n], cols), gv) for n, gv in train]
    guesses = {}
    for n in targets:
        v = row_vec(data[n], cols)
        g = {}
        if tvecs:
            ds = sorted(((dist(v, tv), idx) for idx, (tv, _) in enumerate(tvecs)))
            near = ds[:k]
            ws = [1.0 / (d + 1e-6) for d, _ in near]
            sw = sum(ws)
            for j, gi in enumerate(goals):
                est = sum(w * tvecs[idx][1][j] for w, (_, idx) in zip(ws, near)) / sw
                g[header[gi]] = round(est, 4)
        guesses[str(n)] = g
    return guesses


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    guesses = predict(header, data)
    print("Guessed goals for uncosted plans (distance-weighted average of the 5 most "
          "similar costed plans):")
    for n, g in guesses.items():
        print(f"row {n}: " + ", ".join(f"{k}={v}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
