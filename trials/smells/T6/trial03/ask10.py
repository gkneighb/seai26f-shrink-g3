import sys, json
from ezr import Tbl, csv, srand, the, some
import ask7


def true_scores(tbl):
    ys = tbl.cols.y
    out = {}
    for i, r in enumerate(tbl.rows):
        if all(isinstance(r[y.at], (int, float)) for y in ys):
            out[i] = tbl.disty(r)
    return out


def dense_ranks(vals, eps=1e-9):
    order = sorted(set(round(v / eps) for v in vals.values()))
    return {k: order.index(round(v / eps)) for k, v in vals.items()}


def compare(path, k=12):
    tbl = Tbl(csv(path))
    sc = true_scores(tbl)
    looked, picks = ask7.run(path, k)
    picks = [p for p in picks if p in sc]
    pick = picks[0] if picks else None
    srand(the.seed + 7)
    pool = sorted(sc)
    rnd = some(pool, k)
    best_i = min(pool, key=lambda i: (sc[i], i))
    rnd_best = min(rnd, key=lambda i: (sc[i], i))
    vals = {"picker": sc[pick] if pick is not None else float("inf"),
            "random": sc[rnd_best],
            "best": sc[best_i]}
    return vals, dense_ranks(vals), pick, rnd, best_i, len(looked)


def main(argv):
    vals, rk, pick, rnd, best_i, nlook = compare(argv[1])
    print("Distance to smelly (0 = smelliest possible; lower is better):")
    print("  my picker (goals of %d rows looked at): row %s, %.3f, rank %d"
          % (nlook, pick, vals["picker"], rk["picker"]))
    print("  best of 12 random rows %s: %.3f, rank %d"
          % (rnd, vals["random"], rk["random"]))
    print("  worst offender in codebase: row %d, %.3f, rank %d"
          % (best_i, vals["best"], rk["best"]))
    print("RESULT " + json.dumps({"ranks": rk, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv)
