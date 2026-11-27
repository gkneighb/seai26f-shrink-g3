import sys, json
from ezr import Tbl, csv


def gscore(t, row):
    # Mean of goal values (higher = smellier); None if any goal is unknown.
    vals = []
    for y in t.cols.y:
        v = row[y.at]
        if v == "?" or not isinstance(v, (int, float)):
            return None
        vals.append(v)
    return sum(vals) / len(vals) if vals else None


def predict(t, row, pool, k=7):
    near = sorted((t.distx(row, p), s) for p, s in pool)[:k]
    w = [1.0 / (d + 0.05) for d, _ in near]
    return sum(wi * s for wi, (_, s) in zip(w, near)) / sum(w)


def main(path, only=None):
    src = csv(path)
    header = next(src)
    rows = list(src)
    ids = list(range(len(rows)))
    if only:
        ids = [i for i in only if 0 <= i < len(rows)]
    t = Tbl([header])
    pool = []      # (row, score) with known goals
    scores = []
    flagged = []
    seen = 0
    for i in ids:
        r = rows[i]
        if len(pool) >= 10:
            recent = pool[-800:]
            p = predict(t, r, recent)
            q = sorted(scores)[int(0.75 * (len(scores) - 1))]
            lo = min(scores)
            if p >= q and p > lo and len(flagged) <= 0.25 * (seen + 1):
                flagged.append(i)
        # goals now revealed: learn
        s = gscore(t, r)
        t.add(r)
        seen += 1
        if s is not None:
            pool.append((r, s))
            scores.append(s)
    print("Flagged %d of %d arriving methods as likely worst offenders:" % (len(flagged), len(ids)))
    print(flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], [int(a) for a in args[1:]] or None)
