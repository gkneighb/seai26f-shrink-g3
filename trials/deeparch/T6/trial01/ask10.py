import sys, json
from ezr import Tbl, csv, ranks, srand, the, shuffle


def picker(pool, yat):
    lab = pool.acquirer(12)[:12]
    return min(lab, key=lambda r: r[yat])


def main(path, extra):
    t = Tbl(csv(path))
    ys = t.cols.y
    yat = ys[0].at
    idx = {id(r): i for i, r in enumerate(t.rows)}
    known = [r for r in t.rows if all(y_.at is not None and r[y_.at] != "?" for y_ in ys)]
    pool = t.clone(known)
    srand(the.seed)
    first = picker(pool, yat)
    pick = idx[id(first)]
    reps = 20
    pk = [first[yat]]
    for _ in range(reps - 1):
        pk.append(picker(pool, yat)[yat])
    rnd = []
    for _ in range(reps):
        s = shuffle(known)[:12]
        rnd.append(min(r[yat] for r in s))
    bestv = min(r[yat] for r in known)
    bs = [bestv] * reps
    res = ranks({"picker": pk, "random": rnd, "best": bs})
    rk = res["ranks"]
    mean = lambda v: sum(v) / len(v)
    print("Best-of-12 bill over %d repeats (lower is better):" % reps)
    print("  picker (active learning, 12 labels): mean %.4g, rank %d" % (mean(pk), rk["picker"]))
    print("  random 12 configs:                   mean %.4g, rank %d" % (mean(rnd), rk["random"]))
    print("  cheapest config ever seen:           %.4g, rank %d" % (bestv, rk["best"]))
    print("Picker chose row %d with bill %s" % (pick, first[yat]))
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"], "random": rk["random"],
                                            "best": rk["best"]}, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
