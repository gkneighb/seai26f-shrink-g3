import sys
import json
import math

from ask1 import load, goal_columns, to_num


def input_columns(header, goals):
    gi = {g[0] for g in goals}
    cols = []
    for i, name in enumerate(header):
        name = name.strip()
        if i in gi or name.endswith("X") or name.endswith("+") or name.endswith("-"):
            continue
        cols.append((i, name[0].isupper()))
    return cols


def cell(r, i):
    return r[i].strip() if i < len(r) else "?"


def predict(header, rows, k=5):
    goals = goal_columns(header)
    ins = input_columns(header, goals)

    def gvals(r):
        return [to_num(cell(r, i)) for i, _, _ in goals]

    train, targets = [], []
    for idx, r in enumerate(rows):
        gv = gvals(r)
        if all(v is not None for v in gv):
            train.append((idx, gv))
        elif all(v is None for v in gv):
            targets.append(idx)

    lo, hi = {}, {}
    for i, isnum in ins:
        if isnum:
            vs = [to_num(cell(r, i)) for r in rows]
            vs = [v for v in vs if v is not None]
            if vs:
                lo[i], hi[i] = min(vs), max(vs)

    def dist(a, b):
        d = 0.0
        for i, isnum in ins:
            x, y = cell(a, i), cell(b, i)
            if x in ("?", "") or y in ("?", ""):
                d += 1.0
            elif isnum:
                xv, yv = to_num(x), to_num(y)
                if xv is None or yv is None:
                    d += 1.0
                    continue
                span = hi.get(i, 0) - lo.get(i, 0)
                d += ((xv - yv) / span) ** 2 if span else 0.0
            else:
                d += 0.0 if x == y else 1.0
        return math.sqrt(d)

    guesses = {}
    for t in targets:
        ds = sorted((dist(rows[t], rows[idx]), idx, gv) for idx, gv in train)
        near = ds[:k]
        ws = [1.0 / (d + 1e-6) for d, _, _ in near]
        tot = sum(ws)
        g = {}
        for j, (_, name, _) in enumerate(goals):
            if near:
                g[name] = sum(w * n[2][j] for w, n in zip(ws, near)) / tot
            else:
                g[name] = 0.0
        guesses[str(t)] = g
    return goals, guesses


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    goals, guesses = predict(header, rows)
    print("Guessed goals for uncosted plans (inverse-distance weighted average of")
    print("the 5 most similar costed plans):")
    names = [g[1] for g in goals]
    print("row\t" + "\t".join(names))
    for r, g in guesses.items():
        print(r + "\t" + "\t".join("%.4g" % g[n] for n in names))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
