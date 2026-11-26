import sys
import json
import math
from ask1 import load, goal_indices, to_num
from ask2 import input_columns, column_kinds, predict


def fmt(v):
    if isinstance(v, float) and v == int(v):
        return int(v)
    return v


def candidate_values(header, data, i):
    vals = set(r[i] for r in data if i < len(r) and r[i] not in ("?", ""))
    if header[i][0].isupper():
        nums = sorted(set(to_num(v) for v in vals if to_num(v) is not None))
        if len(nums) > 12:
            nums = sorted(set(nums[int(k * (len(nums) - 1) / 11)] for k in range(12)))
        return nums
    return sorted(vals)


def cost_of(header, kinds, row, changes):
    c = 0.0
    for i, v in changes.items():
        if kinds[i][0] == "num":
            x = to_num(row[i])
            span = kinds[i][2] - kinds[i][1]
            c += abs(v - x) / span if (x is not None and span) else 1.0
        else:
            c += 1.0
    return c


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    header, data = load(sys.argv[1])
    row_id = int(sys.argv[2])
    gi = goal_indices(header)
    ri = header.index("RISKS-")
    rname = "RISKS-"
    cols = input_columns(header)
    kinds = column_kinds(header, data, cols)

    complete = [r for r in range(len(data))
                if all((to_num(data[r][g]) if g < len(data[r]) else None) is not None for g in gi)]
    risks = sorted((to_num(data[r][ri]) for r in range(len(data))
                    if ri < len(data[r]) and to_num(data[r][ri]) is not None), reverse=True)
    k = max(1, int(round(len(risks) * 0.25)))
    cutoff = risks[k - 1]
    cur = to_num(data[row_id][ri]) if ri < len(data[row_id]) else None
    print("Riskiest quarter: RISKS- >= %s (%d of %d rows)" % (cutoff, k, len(risks)))
    if cur is not None and cur < cutoff:
        print("Row %d has risk %s: it is not in the riskiest quarter. No change needed." % (row_id, cur))
        print("RESULT " + json.dumps({"changes": {}}))
        return
    train = [r for r in complete if r != row_id]
    base = data[row_id]

    def pred_risk(changes):
        row = list(base)
        for i, v in changes.items():
            row[i] = str(v)
        nd = data + [row]
        return predict(header, nd, len(data), train, kinds, gi)[rname]

    print("Row %d: risk %s, model estimate %s" % (row_id, cur, pred_risk({})))

    options = []
    for i in cols:
        for v in candidate_values(header, data, i):
            same = (to_num(base[i]) == v) if header[i][0].isupper() else base[i] == v
            if not same:
                options.append((i, v))

    singles = []
    for i, v in options:
        ch = {i: v}
        singles.append((pred_risk(ch), cost_of(header, kinds, base, ch), ch))
    feas = [s for s in singles if s[0] < cutoff]
    best = None
    if feas:
        best = min(feas, key=lambda s: (s[1], s[0]))
    else:
        bycol = {}
        for p, c, ch in singles:
            i = next(iter(ch))
            if i not in bycol or p < bycol[i][0]:
                bycol[i] = (p, c, ch)
        top = sorted(bycol, key=lambda i: bycol[i][0])[:8]
        pairs = []
        for a in range(len(top)):
            for b in range(a + 1, len(top)):
                for i, v in options:
                    if i != top[a]:
                        continue
                    for j, w in options:
                        if j != top[b]:
                            continue
                        ch = {i: v, j: w}
                        pairs.append((pred_risk(ch), cost_of(header, kinds, base, ch), ch))
        feas = [s for s in pairs if s[0] < cutoff]
        if feas:
            best = min(feas, key=lambda s: (s[1], s[0]))
        else:
            cands = pairs or singles
            best = min(cands, key=lambda s: s[0])
            for _ in range(3):
                if best[0] < cutoff:
                    break
                ext = []
                for i, v in options:
                    if i in best[2]:
                        continue
                    ch = dict(best[2])
                    ch[i] = v
                    ext.append((pred_risk(ch), cost_of(header, kinds, base, ch), ch))
                if not ext:
                    break
                nb = min(ext, key=lambda s: s[0])
                if nb[0] >= best[0]:
                    break
                best = nb
    if best is None:
        print("No change found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    p, c, ch = best
    out = {header[i]: fmt(v) for i, v in ch.items()}
    print("Smallest recommended change (estimated risk %s vs cutoff %s):" % (p, cutoff))
    for i, v in ch.items():
        print("  %s: %s -> %s" % (header[i], base[i], fmt(v)))
    if p >= cutoff:
        print("Note: no tested change clearly clears the cutoff; this is the best found.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
