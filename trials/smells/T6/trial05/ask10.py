import sys, json
from ezr import csv, some, srand
from ask7 import prior


def gval(r, goals):
    g = [r[j] for j in goals]
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in g):
        return None
    return sum(g)


def main(path, only=None):
    src = list(csv(path))
    names, rows = src[0], src[1:]
    ids = list(range(len(rows)))
    if only:
        ids = [i for i in only if 0 <= i < len(rows)]
    goals = [j for j, n in enumerate(names) if n.endswith(("+", "-"))]
    hidden = []
    for i in ids:
        r = list(rows[i])
        for j in goals:
            r[j] = "?"
        hidden.append(r)
    pr = prior(names, hidden)
    order = sorted(range(len(ids)), key=lambda k: (-pr[k], k))
    val = {i: gval(rows[i], goals) for i in ids}
    known = [i for i in ids if val[i] is not None]
    if not known:
        print("No rows with known goals.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0},
                                      "pick": ids[order[0]] if order else None}))
        return
    kset = set(known)
    cand = [ids[k] for k in order if ids[k] in kset][:12]
    pick = max(cand, key=lambda i: (val[i], -cand.index(i)))
    srand(1)
    rnd = some(known, 12)
    rbest = max(val[i] for i in rnd)
    best = max(val[i] for i in known)
    pv = val[pick]
    mean = sum(val[i] for i in known) / len(known)
    print("Score = sum of Is_LM+ and Is_FE+ (0..2, higher = smellier).")
    print("Picker (labelled %d rows): chose row %d, score %s" % (len(cand), pick, pv))
    print("Random 12: best score %s, mean %.3f" % (rbest, sum(val[i] for i in rnd) / len(rnd)))
    print("True best in codebase: score %s (codebase mean %.3f)" % (best, mean))
    vals = {"picker": pv, "random": rbest, "best": best}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {k: distinct.index(v) for k, v in vals.items()}
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], [int(a) for a in args[1:]] or None)
