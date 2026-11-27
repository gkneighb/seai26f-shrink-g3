import sys
import json

from ask1 import load, to_num
from ask2 import prep, build_matrix, train_logreg, predict


def fmtv(v):
    return int(v) if float(v) == int(v) else v


def probs(models, x):
    return [predict(w, b, x) for w, b in models]


def candidates(rows, i, limit=80):
    vals = sorted(set(v for v in (to_num(r[i]) if i < len(r) else None for r in rows)
                      if v is not None))
    if len(vals) > limit:
        vals = [vals[int(t * (len(vals) - 1) / (limit - 1))] for t in range(limit)]
    return vals


def main():
    if len(sys.argv) < 3:
        print("usage: script <csv> <row number>")
        return
    header, rows = load(sys.argv[1])
    k = int(sys.argv[2])
    goals, feats = prep(header, rows)
    X, stats = build_matrix(rows, feats)
    models = []
    for g in goals:
        y = [1 if (to_num(r[g]) or 0) > 0 else 0 for r in rows]
        if sum(y) == 0 or sum(y) == len(y):
            models.append(([0.0] * len(feats), -10.0 if sum(y) == 0 else 10.0))
        else:
            models.append(train_logreg(X, y, epochs=150))
    row = rows[k]
    x = list(X[k])
    cur = probs(models, x)
    print("Row %d current model probabilities (%s): %s"
          % (k, ", ".join(header[g] for g in goals), ", ".join("%.2f" % p for p in cur)))
    cand = {j: candidates(rows, feats[j]) for j in range(len(feats))}
    changes = {}
    used = set()
    for _ in range(6):
        if max(cur) < 0.5:
            break
        best = None
        for j in range(len(feats)):
            if j in used:
                continue
            m, s = stats[j]
            if s == 0:
                continue
            old = to_num(row[feats[j]]) if feats[j] < len(row) else None
            for v in cand[j]:
                if old is not None and v == old:
                    continue
                z = max(-5.0, min(5.0, (v - m) / s))
                xn = list(x)
                xn[j] = z
                p = max(probs(models, xn))
                cost = abs(z - x[j])
                ok = p < 0.5
                key = (0, cost, p) if ok else (1, p, cost)
                if best is None or key < best[0]:
                    best = (key, j, v, z)
        if best is None:
            break
        _, j, v, z = best
        x[j] = z
        used.add(j)
        changes[header[feats[j]]] = fmtv(v)
        cur = probs(models, x)
    if not changes:
        print("No change needed: the model does not flag this method.")
    else:
        print("Smallest change found:")
        for n, v in changes.items():
            old = row[header.index(n)]
            print("- set %s from %s to %s" % (n, old, v))
        print("Resulting probabilities: %s" % ", ".join("%.2f" % p for p in cur))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
