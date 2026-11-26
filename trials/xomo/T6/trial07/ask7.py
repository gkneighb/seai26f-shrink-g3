import sys, json
from ezr import Tbl, csv, srand, shuffle

BUDGET = 12
EXPLORE = 5


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def select(path):
    src = list(csv(path))
    names, rows = src[0], src[1:]
    ys = [i for i, s in enumerate(names)
          if s.endswith(("+", "-")) and not s.endswith("X")]
    heaven = {a: (0 if names[a].endswith("-") else 1) for a in ys}
    # hidden-goal copy: the table never sees any goal value
    masked = [[("?" if j in heaven else v) for j, v in enumerate(r)] for r in rows]
    tbl = Tbl([names] + masked)
    n = len(rows)
    srand(1234567891)
    labelled = {}

    def look(i):
        if i in labelled:
            return
        labelled[i] = [rows[i][a] for a in ys]

    def labellable(i):
        return all(isnum(rows[i][a]) for a in ys)

    cands = [i for i in range(n) if labellable(i)]
    order = shuffle(cands)

    def dys():
        idx = list(labelled)
        vals = [labelled[i] for i in idx]
        lo = [min(v[k] for v in vals) for k in range(len(ys))]
        hi = [max(v[k] for v in vals) for k in range(len(ys))]
        out = {}
        for i, v in zip(idx, vals):
            s = 0.0
            for k, a in enumerate(ys):
                x = (v[k] - lo[k]) / ((hi[k] - lo[k]) or 1)
                s += (x - heaven[a]) ** 2
            out[i] = (s / len(ys)) ** 0.5
        return out

    def predict(i, d, k=3):
        near = sorted(d, key=lambda j: tbl.distx(masked[i], masked[j]))[:k]
        ws = [1.0 / (tbl.distx(masked[i], masked[j]) + 1e-3) for j in near]
        return sum(w * d[j] for w, j in zip(ws, near)) / sum(ws)

    if not order:
        return [], []
    look(order[0])
    while len(labelled) < min(EXPLORE, len(order)):
        # farthest-point exploration
        best = max((i for i in order if i not in labelled),
                   key=lambda i: min(tbl.distx(masked[i], masked[j]) for j in labelled))
        look(best)
    while len(labelled) < min(BUDGET, len(order)):
        d = dys()
        rest = [i for i in order if i not in labelled]
        if not rest:
            break
        look(min(rest, key=lambda i: predict(i, d)))
    d = dys()
    score = dict(d)
    for i in cands:
        if i not in score:
            score[i] = predict(i, d)
    picks = sorted(score, key=lambda i: (score[i], i))[:BUDGET]
    return sorted(labelled), picks


def main(path, picks=None):
    labelled, chosen = select(path)
    print("Recommended %d plans for full cost review (best first):" % len(chosen))
    print(chosen)
    print("Goals were looked at for only %d rows: %s" % (len(labelled), labelled))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": chosen}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
