import sys
import json
import statistics

from ask1 import load, to_num
from ask2 import feature_stats, vec, predict

GOAL = "Aws-theano-"


def num(v):
    return int(v) if float(v).is_integer() else v


def run(path, target):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    feats = [k for k in range(len(header)) if k != gi]
    if not (0 <= target < len(rows)):
        print("Row number out of range.")
        print('RESULT {"changes": {}}')
        return
    bills = []
    known = []
    for i, r in enumerate(rows):
        g = to_num(r[gi]) if gi < len(r) else None
        if g is not None:
            bills.append(g)
            if i != target:
                known.append((i, g))
    if not bills or not known:
        print("Not enough data.")
        print('RESULT {"changes": {}}')
        return
    med = statistics.median(bills)
    idx = [i for i, _ in known]
    ys = [y for _, y in known]
    stats = feature_stats(rows, [k for k in feats], idx)
    tv = [vec(rows[i], stats) for i in idx]
    base_row = list(rows[target]) + [""] * (len(header) - len(rows[target]))
    own = to_num(base_row[gi])
    base_pred = predict(tv, ys, vec(base_row, stats))
    print(f"Typical (median) bill: {med:.4g}")
    if own is not None:
        print(f"Row {target}: actual bill {own:.4g}; model estimate {base_pred:.4g}")
    else:
        print(f"Row {target}: model estimate {base_pred:.4g}")
    if own is not None and own < med:
        print("This config is already under the typical bill; no change needed.")
        print('RESULT {"changes": {}}')
        return

    cand = {}
    for k in stats:
        vals = sorted(set(v for v in (to_num(r[k]) if k < len(r) else None for r in rows) if v is not None))
        cand[k] = vals

    def pred_with(ch):
        r = list(base_row)
        for k, v in ch.items():
            r[k] = repr(float(v))
        return predict(tv, ys, vec(r, stats))

    def cost(ch):
        c = 0.0
        for k, v in ch.items():
            cur = to_num(base_row[k])
            sd = stats[k][1]
            c += 1.0 if cur is None else abs(v - cur) / sd
        return c

    best = None
    singles = []
    for k in cand:
        cur = to_num(base_row[k])
        for v in cand[k]:
            if cur is not None and v == cur:
                continue
            p = pred_with({k: v})
            singles.append((p, k, v))
            if p < med:
                c = cost({k: v})
                if best is None or c < best[0]:
                    best = (c, {k: v}, p)
    if best is None:
        small = {}
        for k in cand:
            vals = cand[k]
            if len(vals) > 10:
                vals = [vals[len(vals) * j // 10] for j in range(10)] + [vals[-1]]
            small[k] = vals
        ks = list(small)
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                for va in small[ks[a]]:
                    for vb in small[ks[b]]:
                        ch = {ks[a]: va, ks[b]: vb}
                        p = pred_with(ch)
                        if p < med:
                            c = cost(ch)
                            if best is None or c < best[0]:
                                best = (c, ch, p)
    changes = {}
    if best is None:
        singles.sort()
        if singles:
            p, k, v = singles[0]
            changes = {header[k]: num(v)}
            print(f"No change was predicted to get under the median; the best single step is "
                  f"{header[k]} -> {num(v)} (estimated bill {p:.4g}).")
        else:
            print("No change found.")
    else:
        c, ch, p = best
        for k, v in ch.items():
            changes[header[k]] = num(v)
            print(f"Change {header[k]}: {base_row[k]} -> {num(v)}")
        print(f"Estimated bill after change: {p:.4g} (below typical {med:.4g}).")
    print("RESULT " + json.dumps({"changes": changes}))


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    run(sys.argv[1], int(sys.argv[2]))


if __name__ == "__main__":
    main()
