import sys, json
from ezr import Tbl, csv, srand, shuffle, ranks, the


def run(path, trials=20):
    rows = list(csv(path))
    names = rows[0]
    gi = [i for i, n in enumerate(names) if n.endswith(("+", "-"))]
    keep = [(k, r) for k, r in enumerate(rows[1:])
            if all(r[g] != "?" for g in gi)]
    t = Tbl([names] + [r for _, r in keep])
    orig = {id(r): k for k, r in keep}
    ys = {id(r): t.disty(r) for r in t.rows}
    best = min(ys.values())
    cap = min(12, the.budget)
    cap = 12

    def picker():
        lab = t.acquirer(cap)[:cap]
        b = min(lab, key=lambda r: ys[id(r)])
        return b

    def rand12():
        s = shuffle(t.rows)[:12]
        return min(ys[id(r)] for r in s)

    srand(the.seed)
    first = picker()
    pick = orig[id(first)]
    P, R = [ys[id(first)]], [rand12()]
    for i in range(trials - 1):
        srand(the.seed + i + 1)
        P.append(ys[id(picker())])
        R.append(rand12())
    B = [best] * trials
    rk = ranks({"picker": P, "random": R, "best": B})["ranks"]
    mean = lambda x: sum(x) / len(x)
    print("Distance to heaven (0 = best), over %d trials:" % trials)
    print("  picker (<=12 labels): mean %.4f" % mean(P))
    print("  12 random rows (best of them): mean %.4f" % mean(R))
    print("  best row in codebase: %.4f" % best)
    print("Ranks (0 = best):", rk)
    print("Picker chose row %d" % pick)
    return {"ranks": {"picker": rk["picker"], "random": rk["random"],
                      "best": rk["best"]}, "pick": pick}


if __name__ == "__main__":
    out = run(sys.argv[1])
    print("RESULT " + json.dumps(out))
