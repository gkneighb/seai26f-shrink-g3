import sys, json
from ezr import Tbl, csv, some, srand

K = 7


def vec(tbl, row):
    out = []
    for c in tbl.cols.x:
        v = row[c.at]
        out.append(0.5 if v == "?" else c.norm(v))
    return out


def main(path, extra):
    srand(1)
    rows = list(csv(path))
    tbl = Tbl(rows)
    ys = tbl.cols.y
    data = tbl.rows
    unknown = [i for i, r in enumerate(data) if any(r[y.at] == "?" for y in ys)]
    targets = list(unknown)
    for e in extra:
        if 0 <= e < len(data) and e not in targets:
            targets.append(e)
    tset = set(targets)
    train = [i for i, r in enumerate(data)
             if all(r[y.at] != "?" for y in ys)]
    if len(train) > 3000:
        train = [train[0]] + [train[j] for j in range(1, len(train))][:0] + \
                [i for i in some(train, 3000)]
    vecs = {i: vec(tbl, data[i]) for i in train}
    guesses = {}
    for t in targets:
        v = vec(tbl, data[t])
        ds = []
        for i in train:
            if i == t:
                continue
            w = vecs[i]
            d = sum((a - b) ** 2 for a, b in zip(v, w))
            ds.append((d, i))
        ds.sort()
        nb = ds[:K]
        g = {}
        for y in ys:
            if nb:
                ws = [1.0 / (1e-6 + d ** 0.5) for d, _ in nb]
                s = sum(w * data[i][y.at] for w, (d, i) in zip(ws, nb))
                g[y.name] = round(s / sum(ws), 4)
            else:
                g[y.name] = 0
        guesses[str(t)] = g
    for k, g in guesses.items():
        lm, fe = g.get("Is_LM+", 0), g.get("Is_FE+", 0)
        verdict = ("both" if lm >= .5 and fe >= .5 else
                   "long method" if lm >= .5 else
                   "feature envy" if fe >= .5 else "neither")
        print("row %s: LM=%.2f FE=%.2f -> %s" % (k, lm, fe, verdict))
    out = {k: g for k, g in guesses.items() if int(k) in set(unknown)}
    if not unknown:
        out = guesses
    print("RESULT " + json.dumps({"guesses": out}))


if __name__ == "__main__":
    args = sys.argv[1:]
    extra = []
    for a in args[1:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    main(args[0], extra)
