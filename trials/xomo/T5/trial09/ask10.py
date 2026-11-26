import sys
from ezr import Tbl, csv, srand, shuffle, ranks, the, rounded


def load(path):
    rows = list(csv(path))
    head = list(rows[0])
    for j, name in enumerate(head):
        if name[:1].isupper():
            for r in rows[1:]:
                v = r[j]
                if v != "?" and not isinstance(v, (int, float)):
                    head[j] = name[:1].lower() + name[1:]
                    break
    return Tbl([head] + rows[1:])


def main(path, trials=20):
    t = load(path)
    idx = {id(r): i for i, r in enumerate(t.rows)}
    d = {id(r): t.disty(r) for r in t.rows}
    best = min(d.values())
    budget = the.budget
    pick_scores, rand_scores, pick = [], [], None
    for k in range(trials):
        srand(the.seed + k)
        lab = t.acquirer(budget)
        win = lab[0]
        pick_scores.append(d[id(win)])
        if k == 0:
            pick = idx[id(win)]
        srand(the.seed + 1000 + k)
        sample = shuffle(t.rows)[:budget]
        rand_scores.append(min(d[id(r)] for r in sample))
    res = ranks({"picker": pick_scores, "random": rand_scores,
                 "best": [best] * trials})
    rk = res["ranks"]
    print("rows: %d, budget: %d, trials: %d" % (len(t.rows), budget, trials))
    for name, xs in (("picker", pick_scores), ("random", rand_scores),
                     ("best", [best] * trials)):
        xs = sorted(xs)
        print("%-7s d2h median %s  mean %s  rank %d" % (
            name, rounded(xs[len(xs) // 2], 3),
            rounded(sum(xs) / len(xs), 3), rk[name]))
    print("picker chose row %d (d2h %s); best in set d2h %s" % (
        pick, rounded(pick_scores[0], 3), rounded(best, 3)))
    import json
    print("RESULT " + json.dumps({
        "ranks": {"picker": rk["picker"], "random": rk["random"],
                  "best": rk["best"]},
        "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1])
