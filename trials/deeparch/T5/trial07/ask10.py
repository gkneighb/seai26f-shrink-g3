import sys
import ezr
from ezr import Tbl, srand, shuffle, ranks, csv, the


def load(path, subset=None):
    src = list(csv(path))
    header, data = src[0], src[1:]
    gi = len(header) - 1
    keep = []
    for i, r in enumerate(data):
        if subset is not None and i not in subset:
            continue
        if r[gi] == "?":
            continue
        keep.append((i, r))
    tbl = Tbl([header] + [r for _, r in keep])
    idx = {id(r): i for i, r in keep}
    # Tbl.add stores the same row objects, so identity mapping holds
    return tbl, idx, gi


def picker(tbl, budget=12):
    lab = tbl.acquirer(budget)
    return lab[0]


def main(path, subset=None):
    tbl, idx, gi = load(path, subset)
    rows = tbl.rows
    trials = 20
    base = the.seed
    pick_vals, rand_vals = [], []
    pick_row = None
    for k in range(trials):
        srand(base + k)
        p = picker(tbl, 12)
        pick_vals.append(p[gi])
        if k == 0:
            pick_row = idx[id(p)]
        rs = shuffle(rows)[:12]
        rand_vals.append(min(r[gi] for r in rs))
    best_row = min(rows, key=lambda r: r[gi])
    best_val = best_row[gi]
    best_vals = [best_val] * trials

    res = ranks({"picker": pick_vals, "random": rand_vals, "best": best_vals})
    rk = res["ranks"]

    def med(v):
        s = sorted(v)
        return s[len(s) // 2]

    print("rows:", len(rows))
    print("cheapest config ever seen: row %d, bill %s" % (idx[id(best_row)], best_val))
    print("picker (12 labels) median bill: %s, chosen row %d, bill %s"
          % (med(pick_vals), pick_row, pick_vals[0]))
    print("random 12 median best bill: %s" % med(rand_vals))
    print("ranks (0 best):", rk)
    import json
    out = {"ranks": {"picker": rk["picker"], "random": rk["random"], "best": rk["best"]},
           "pick": pick_row}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    sub = None
    if len(sys.argv) > 2:
        sub = set(int(a) for a in sys.argv[2:])
    main(sys.argv[1], sub)
