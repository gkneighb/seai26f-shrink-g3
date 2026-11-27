import sys
import json

from ask1 import load, num, ranks, score_rows

GOALS = ["Is_LM+", "Is_FE+"]


def to_num(v):
    x = num(v)
    if x is not None:
        return x
    if isinstance(v, str):
        s = v.strip().lower()
        if s == "true":
            return 1.0
        if s == "false":
            return 0.0
    return None


def is_missing(v):
    return v is None or str(v).strip() in ("?", "")


def features(rows, cols):
    mat = [[0.5] * len(cols) for _ in rows]
    for j, c in enumerate(cols):
        vals = [to_num(r.get(c)) for r in rows]
        rk = ranks(vals)
        for i, v in enumerate(vals):
            mat[i][j] = rk[i] if v is not None else 0.5
    return mat


def guess(rows, k=7):
    cols = [c for c in rows[0].keys() if c not in GOALS and c and c[-1] != "X"]
    unknown = [i for i, r in enumerate(rows)
               if all(is_missing(r.get(g)) for g in GOALS)]
    known = [i for i, r in enumerate(rows)
             if all(not is_missing(r.get(g)) and num(r.get(g)) is not None
                    for g in GOALS)]
    out = {}
    if not unknown:
        return out
    mat = features(rows, cols)
    scores = score_rows(rows)
    for u in unknown:
        if not known:
            h = scores[u]
            out[u] = {g: (1 if h > 0.6 else 0) for g in GOALS}
            continue
        d = []
        for t in known:
            s = 0.0
            a, b = mat[u], mat[t]
            for j in range(len(cols)):
                s += (a[j] - b[j]) ** 2
            d.append((s ** 0.5, t))
        d.sort()
        nn = d[:k]
        res = {}
        for g in GOALS:
            wsum = 0.0
            acc = 0.0
            for dist, t in nn:
                w = 1.0 / (dist + 1e-6)
                wsum += w
                acc += w * num(rows[t][g])
            p = acc / wsum if wsum else 0.0
            res[g] = 1 if p >= 0.5 else 0
        out[u] = res
    return out


def main():
    rows = load(sys.argv[1])
    if not rows:
        print("No data.")
        print("RESULT " + json.dumps({"guesses": {}}))
        return
    g = guess(rows)
    print("Guesses for new methods (1 = has smell):")
    for i, res in g.items():
        lm, fe = res["Is_LM+"], res["Is_FE+"]
        if lm and fe:
            verdict = "both long method and feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {i}: {verdict}")
    print("RESULT " + json.dumps({"guesses": {str(i): v for i, v in g.items()}}))


if __name__ == "__main__":
    main()
