import sys
import json
from itertools import combinations

from ask1 import load, to_num
from ask2 import feature_indices, build_ranges, distance


def predict_risk(header, data, row, feats, ranges, ri, pool, k=5):
    near = sorted((distance(header, row, data[r], feats, ranges), r) for r in pool)[:k]
    ws = [1.0 / (d + 1e-6) for d, _ in near]
    return sum(w * to_num(data[r][ri]) for w, (_, r) in zip(ws, near)) / sum(ws)


def fmt(header, i, v):
    if header[i][0].isupper():
        f = float(v)
        return int(f) if f == int(f) else f
    return v


def analyse(path, target):
    header, data = load(path)
    ri = header.index("RISKS-")
    risks = {r: to_num(row[ri]) for r, row in enumerate(data) if ri < len(row)}
    risks = {r: v for r, v in risks.items() if v is not None}
    order = sorted(risks, key=lambda r: -risks[r])
    nq = max(1, len(order) // 4)
    top = set(order[:nq])
    cutoff = risks[order[nq - 1]]
    if target not in top:
        print(f"Row {target} is not in the riskiest quarter (risk {data[target][ri]}, cutoff {cutoff}). No change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    feats = feature_indices(header)
    ranges = build_ranges(header, data, feats)
    pool = [r for r in risks if r != target]
    base_row = list(data[target])
    base_pred = predict_risk(header, data, base_row, feats, ranges, ri, pool)
    print(f"Row {target} has RISKS-={data[target][ri]}; riskiest quarter starts at {cutoff} ({nq} of {len(order)} rows).")
    print(f"Model-estimated risk of the current plan: {base_pred:.4f}")

    def cost(i, v):
        old = base_row[i]
        if header[i][0].isupper():
            a, b = to_num(old), to_num(v)
            if a is None or b is None or i not in ranges:
                return 1.0
            lo, hi = ranges[i]
            return abs(a - b) / (hi - lo) if hi > lo else 0.0
        return 1.0

    singles = {}
    for i in feats:
        vals = sorted(set(r[i] for r in data if i < len(r) and r[i] != "?"))
        best = []
        for v in vals:
            if v == base_row[i]:
                continue
            row = list(base_row)
            row[i] = v
            p = predict_risk(header, data, row, feats, ranges, ri, pool)
            best.append((p, cost(i, v), v))
        if best:
            singles[i] = best

    options = []
    for i, lst in singles.items():
        for p, c, v in lst:
            options.append((p, c, {i: v}))
    ok = [o for o in options if o[0] < cutoff]
    chosen = None
    if ok:
        chosen = min(ok, key=lambda o: (o[1], o[0]))
    else:
        # try pairs from the best change per column
        bestcol = []
        for i, lst in singles.items():
            bestcol.append((min(lst)[0], i, min(lst)[2]))
        bestcol.sort()
        bestcol = bestcol[:10]
        pairs = []
        for (p1, i, v1), (p2, j, v2) in combinations(bestcol, 2):
            row = list(base_row)
            row[i], row[j] = v1, v2
            p = predict_risk(header, data, row, feats, ranges, ri, pool)
            pairs.append((p, cost(i, v1) + cost(j, v2), {i: v1, j: v2}))
        okp = [o for o in pairs if o[0] < cutoff]
        if okp:
            chosen = min(okp, key=lambda o: (o[1], o[0]))
        else:
            allo = options + pairs
            chosen = min(allo, key=lambda o: o[0]) if allo else None
    if chosen is None:
        print("No change found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    p, c, ch = chosen
    out = {}
    for i, v in ch.items():
        out[header[i]] = fmt(header, i, v)
        print(f"Change {header[i]} from {base_row[i]} to {v}.")
    status = "gets out of" if p < cutoff else "does not clearly leave"
    print(f"Estimated risk after change: {p:.4f} (cutoff {cutoff}); this {status} the riskiest quarter.")
    print("RESULT " + json.dumps({"changes": out}))


def main():
    analyse(sys.argv[1], int(sys.argv[2]))


if __name__ == "__main__":
    main()
