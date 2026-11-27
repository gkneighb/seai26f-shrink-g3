import sys
import json
import itertools
from ask1 import load, to_num
from ask7 import features, predict

GOAL = "Aws-theano-"


def fmt(x):
    return int(x) if float(x).is_integer() else x


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    header, rows = load(sys.argv[1])
    row = int(sys.argv[2])
    gi = header.index(GOAL)
    cols = [j for j in range(len(header))
            if j != gi and not header[j].endswith("X")]
    feats = features(header, rows, gi)
    goals = {}
    for i, r in enumerate(rows):
        v = to_num(r[gi]) if gi < len(r) else None
        if v is not None:
            goals[i] = v
    sv = sorted(goals.values())
    n = len(sv)
    med = sv[n // 2] if n % 2 else (sv[n // 2 - 1] + sv[n // 2]) / 2.0
    lab = {i: g for i, g in goals.items() if i != row}
    cur = goals.get(row)
    if cur is None:
        cur = predict(feats[row], lab, feats)
    print("Typical (median) bill: %.4f; row %d bill: %.4f" % (med, row, cur))
    if cur < med:
        print("Row already under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    # candidate values per column
    cand = []
    rng = []
    for k, j in enumerate(cols):
        xs = [to_num(r[j]) for r in rows if j < len(r)]
        xs = [x for x in xs if x is not None]
        lo, hi = (min(xs), max(xs)) if xs else (0.0, 1.0)
        rng.append((hi - lo) or 1.0)
        cand.append((sorted(set(xs)), lo))
    base = feats[row]

    def options(k):
        j = cols[k]
        vals, lo = cand[k]
        cur_x = to_num(rows[row][j]) if j < len(rows[row]) else None
        out = []
        for v in vals:
            if cur_x is not None and v == cur_x:
                continue
            c = abs(v - cur_x) / rng[k] if cur_x is not None else 1.0
            out.append((c, v, (v - lo) / rng[k]))
        return out

    opts = [options(k) for k in range(len(cols))]
    best = None  # (ncols, cost, pred, changes)
    for k in range(len(cols)):
        for c, v, nf in opts[k]:
            f = list(base)
            f[k] = nf
            p = predict(f, lab, feats)
            if p < med:
                key = (1, c)
                if best is None or key < best[0]:
                    best = (key, p, {k: v})
    if best is None:
        for k1, k2 in itertools.combinations(range(len(cols)), 2):
            for c1, v1, n1 in opts[k1]:
                for c2, v2, n2 in opts[k2]:
                    f = list(base)
                    f[k1] = n1
                    f[k2] = n2
                    p = predict(f, lab, feats)
                    if p < med:
                        key = (2, c1 + c2)
                        if best is None or key < best[0]:
                            best = (key, p, {k1: v1, k2: v2})
    changes = {}
    if best is None:
        print("No small change found that brings the estimated bill under typical.")
    else:
        for k, v in best[2].items():
            changes[header[cols[k]]] = fmt(v)
        print("Smallest change found (estimated bill %.4f):" % best[1])
        for name, v in changes.items():
            print(" %s: %s -> %s" % (name, rows[row][header.index(name)], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
