import sys, json
from ezr import Tbl, csv


def pct_ranks(t, name):
    at = t.cols.names.index(name) if name in t.cols.names else None
    n = len(t.rows)
    if at is None:
        return [0.0] * n
    vals = []
    for i, r in enumerate(t.rows):
        v = r[at]
        vals.append((v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0, i))
    vals.sort()
    out = [0.0] * n
    j = 0
    while j < n:
        k = j
        while k + 1 < n and vals[k + 1][0] == vals[j][0]:
            k += 1
        p = ((j + k) / 2) / max(1, n - 1)
        for m in range(j, k + 1):
            out[vals[m][1]] = p
        j = k + 1
    return out


def prior(t):
    lm = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method"]
    fe = ["ATFD_method", "FDP_method", "CFNAMM_method", "CINT_method"]
    L = [pct_ranks(t, c) for c in lm]
    F = [pct_ranks(t, c) for c in fe]
    n = len(t.rows)
    out = []
    for i in range(n):
        a = sum(c[i] for c in L) / len(L)
        b = sum(c[i] for c in F) / len(F)
        out.append(a + b + a * b)
    return out


def main(path, picks=None):
    t = Tbl(csv(path))
    n = len(t.rows)
    if n == 0:
        print("No methods.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return
    pr = prior(t)
    order = sorted(range(n), key=lambda i: (-pr[i], i))
    spots = [0, 2, 5, 9, 14, 20, 28]
    labelled = []
    for s in spots:
        if s < n and order[s] not in labelled and len(labelled) < 12:
            labelled.append(order[s])
    yat = [c.at for c in t.cols.y]
    gl = {}
    for i in labelled:
        g = [t.rows[i][a] for a in yat]
        gl[i] = sum(v for v in g if isinstance(v, (int, float))) / max(1, len(g))
    final = {}
    for i in range(n):
        if i in gl:
            final[i] = pr[i] * 0.3 + gl[i] * 2
        else:
            ds = sorted((t.distx(t.rows[i], t.rows[j]), j) for j in gl)[:3]
            if ds:
                w = [1.0 / (d + 0.05) for d, _ in ds]
                adj = sum(wi * gl[j] for wi, (_, j) in zip(w, ds)) / sum(w)
            else:
                adj = 0
            final[i] = pr[i] + 0.8 * adj
    top = sorted(range(n), key=lambda i: (-final[i], i))[:12]
    print("Twelve methods to deep-review, best first:")
    for i in top:
        print("row %d (score %.3f)%s" % (i, final[i], " [labelled]" if i in gl else ""))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": top}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
