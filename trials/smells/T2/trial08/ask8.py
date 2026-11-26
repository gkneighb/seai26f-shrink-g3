import sys
import json
import itertools

from ask1 import load, num
from ask2 import prepare, goal_vals, predict


def vec_of(row, use, stats):
    v = []
    for i in use:
        x = num(row[i]) if i < len(row) else None
        lo, hi = stats[i]
        v.append(0.0 if x is None else (x - lo) / (hi - lo))
    return v


def candidates(rows, i, limit=25):
    vals = sorted(set(num(r[i]) for r in rows if i < len(r) and num(r[i]) is not None))
    if len(vals) > limit:
        vals = sorted(set(vals[int(q * (len(vals) - 1) / (limit - 1))] for q in range(limit)))
    return vals


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def solve(header, rows, target):
    goals, feats = prepare(header, rows)
    stats = {}
    for i in feats:
        vals = [num(r[i]) for r in rows if i < len(r)]
        vals = [v for v in vals if v is not None]
        if vals:
            stats[i] = (min(vals), max(vals))
    use = [i for i in feats if i in stats and stats[i][1] > stats[i][0]]
    train = []
    for n, r in enumerate(rows):
        if n == target:
            continue
        gv = goal_vals(r, goals)
        if all(x is not None for x in gv):
            train.append((vec_of(r, use, stats), gv))
    base = list(rows[target]) + ["?"] * max(0, len(header) - len(rows[target]))

    def unflagged(changes):
        row = list(base)
        for i, v in changes.items():
            row[i] = str(v)
        if not train:
            return True
        p = predict(train, vec_of(row, use, stats), len(goals))
        return not any(p)

    def cost(changes):
        c = 0.0
        for i, v in changes.items():
            x = num(base[i])
            x = stats[i][0] if x is None else x
            c += abs(v - x) / (stats[i][1] - stats[i][0])
        return c

    if unflagged({}):
        return {}, "model already predicts no smell for this row"
    cands = {i: candidates(rows, i) for i in use}
    best = None
    for i in use:
        for v in cands[i]:
            if num(base[i]) == v:
                continue
            ch = {i: v}
            if unflagged(ch):
                c = cost(ch)
                if best is None or c < best[0]:
                    best = (c, ch)
    if best:
        return best[1], "single change"
    # pairs among smell-related columns
    pref = {"LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
            "MAXNESTING_method", "CC_method", "CM_method", "NOLV_method",
            "FANOUT_method", "CINT_method", "CDISP_method", "NOP_method",
            "CFNAMM_method", "CLNAMM_method", "LAA_method"}
    pc = [i for i in use if header[i] in pref]
    small = {i: candidates(rows, i, 8) for i in pc}
    for a, b in itertools.combinations(pc, 2):
        for va in small[a]:
            for vb in small[b]:
                ch = {a: va, b: vb}
                if unflagged(ch):
                    c = cost(ch)
                    if best is None or c < best[0]:
                        best = (c, ch)
    if best:
        return best[1], "two changes"
    # fallback: lower all smell columns to the minimum, then relax
    ch = {i: stats[i][0] for i in pc}
    if unflagged(ch):
        return ch, "many changes"
    ch = {i: stats[i][0] for i in use}
    return ch, "all metrics at minimum (may not suffice)"


def main():
    header, rows = load(sys.argv[1])
    target = int(sys.argv[2])
    changes, note = solve(header, rows, target)
    out = {}
    print(f"Row {target}: smallest change to un-flag (Is_LM+ and Is_FE+ both 0), {note}:")
    for i, v in changes.items():
        old = rows[target][i] if i < len(rows[target]) else "?"
        print(f"  {header[i]}: {old} -> {fmt(v)}")
        out[header[i]] = fmt(v)
    if not changes:
        print("  no change needed")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
