import sys, json
from ezr import Tbl, csv


def guess_rows(t, targets, k=7, cap=1500):
    ys = t.cols.y
    known = [r for r in t.rows if all(r[y.at] != "?" for y in ys)]
    if len(known) > cap:
        step = len(known) / cap
        known = [known[int(i * step)] for i in range(cap)]
    out = {}
    for i in targets:
        row = t.rows[i]
        if not known:
            out[str(i)] = {y.name: 0 for y in ys}
            continue
        near = sorted(known, key=lambda r: t.distx(row, r))[:k]
        g = {}
        for y in ys:
            w = [1.0 / (t.distx(row, r) + 0.05) for r in near]
            p = sum(wi * r[y.at] for wi, r in zip(w, near)) / sum(w)
            g[y.name] = 1 if p >= 0.5 else 0
        out[str(i)] = g
    return out


def main(path, picks=None):
    t = Tbl(csv(path))
    ys = t.cols.y
    targets = [i for i, r in enumerate(t.rows)
               if all(r[y.at] == "?" for y in ys)]
    for p in picks or []:
        try:
            n = int(p)
        except ValueError:
            continue
        if 0 <= n < len(t.rows) and n not in targets:
            targets.append(n)
    guesses = guess_rows(t, targets)
    print("Guesses (1 = has the smell) for Is_LM+ (long method) and Is_FE+ (feature envy):")
    for i in targets:
        g = guesses[str(i)]
        print("row %d: %s" % (i, ", ".join("%s=%s" % (k, v) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
