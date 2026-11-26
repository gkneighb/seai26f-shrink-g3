import sys
import json
from ezr import Tbl, csv, shuffle, srand, ranks, the


def run_picker(header, data, xs, ys, full, cap):
    hidden, blank = {}, []
    for i, r in enumerate(data):
        hidden.setdefault(tuple(r[a] for a in xs), []).append(i)
        b = list(r)
        for a in ys:
            b[a] = "?"
        blank.append(b)
    tbl = Tbl(iter([header] + blank))
    looked = []

    def model(xvals, ny):
        idx = hidden[tuple(xvals)].pop(0)
        looked.append(idx)
        return [data[idx][a] for a in ys]

    tbl.model = model
    lab = tbl.acquirer(cap)
    pos = {id(r): i for i, r in enumerate(blank)}
    best = lab[0]
    return pos[id(best)], full.disty(best), len(looked)


def main(path, picks=None):
    rows = list(csv(path))
    header = rows[0]
    full = Tbl(iter(rows))
    probe = Tbl(iter([header]))
    ys = [c.at for c in probe.cols.y]
    xs = [c.at for c in probe.cols.x]
    data = rows[1:]
    d = full.Y()
    ok = [i for i, r in enumerate(full.rows)
          if all(r[a] != "?" for a in ys)]
    scores = {i: d(full.rows[i]) for i in ok}
    best_i = min(ok, key=lambda i: (scores[i], i))
    best_s = scores[best_i]

    cap = 12
    trials = 20
    pick_scores, rand_scores = [], []
    first = None
    looked = 0
    for t in range(trials):
        i, s, n = run_picker(header, data, xs, ys, full, cap)
        if first is None:
            first, looked = i, n
        pick_scores.append(s)
        r12 = shuffle(ok)[:cap]
        rand_scores.append(min(scores[j] for j in r12))

    res = ranks({"picker": pick_scores, "random": rand_scores,
                 "best": [best_s] * trials})
    rk = res["ranks"]
    mean = lambda v: sum(v) / len(v)
    print("Distance to heaven (lower is better), %d repeats:" % trials)
    print("  picker (looks at %d rows): mean %.4f; first-run pick row %d"
          % (looked, mean(pick_scores), first))
    print("  random 12 (best of them): mean %.4f" % mean(rand_scores))
    print("  best row in whole set: row %d, %.4f" % (best_i, best_s))
    print("Ranks (0 best, ties share):", rk)
    out = {"ranks": {"picker": rk["picker"], "random": rk["random"],
                     "best": rk["best"]},
           "pick": first}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
