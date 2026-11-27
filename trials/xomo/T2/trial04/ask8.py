import json
import sys
from itertools import combinations

from ask1 import load, goal_indices, to_float
from ask2 import feature_indices, build_stats, dist, is_num


def make_predictor(header, rows, ri, train, feats, stats, target, k=5):
    pool = [r for r in train if r != target]

    def pred(row):
        ds = sorted((dist(header, row, rows[r], feats, stats), r) for r in pool)[:k]
        ws = [1.0 / (d + 1e-3) for d, _ in ds]
        return sum(w * to_float(rows[r][ri]) for w, (_, r) in zip(ws, ds)) / sum(ws)
    return pred


def size(header, stats, i, old, new):
    if is_num(header[i]):
        lo, hi = stats[i]
        span = hi - lo
        a, b = to_float(old), to_float(new)
        if a is None or b is None:
            return 1.0
        return abs(a - b) / span if span > 0 else 0.0
    return 1.0


def fmt(header, i, v):
    if is_num(header[i]):
        f = float(v)
        return int(f) if f == int(f) else f
    return v


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        print('RESULT {"changes": {}}')
        return
    header, rows = load(sys.argv[1])
    target = int(sys.argv[2])
    if "RISKS-" not in header or target >= len(rows):
        print("Cannot analyse this row.")
        print('RESULT {"changes": {}}')
        return
    ri = header.index("RISKS-")
    gi = goal_indices(header)
    feats = feature_indices(header, gi)
    train = [r for r in range(len(rows))
             if ri < len(rows[r]) and to_float(rows[r][ri]) is not None]
    ordered = sorted(train, key=lambda r: -to_float(rows[r][ri]))
    nq = max(1, len(ordered) // 4)
    topset = ordered[:nq]
    thr = min(to_float(rows[r][ri]) for r in topset)  # risk must fall below this
    stats = build_stats(header, rows, feats, train)
    row = list(rows[target]) + ["?"] * (len(header) - len(rows[target]))
    cur = to_float(row[ri])
    if cur is None:
        cur = None
    if target not in topset:
        print(f"Row {target} is not in the riskiest quarter (cutoff risk {thr}). No change needed.")
        print('RESULT {"changes": {}}')
        return
    pred = make_predictor(header, rows, ri, train, feats, stats, target)
    base = pred(row)
    print(f"Row {target}: risk {cur}; riskiest quarter starts at {thr} "
          f"({nq} of {len(train)} plans). Model estimate for current plan: {base:.3f}")

    cands = {}
    for i in feats:
        vals = set()
        for r in train:
            if i < len(rows[r]):
                v = rows[r][i].strip()
                if v not in ("?", ""):
                    if is_num(header[i]):
                        f = to_float(v)
                        if f is not None:
                            vals.add(f)
                    else:
                        vals.add(v)
        old = row[i].strip()
        opts = []
        for v in vals:
            if is_num(header[i]):
                if to_float(old) is not None and v == to_float(old):
                    continue
            elif v == old:
                continue
            opts.append(v)
        cands[i] = opts

    def apply(changes):
        r = list(row)
        for i, v in changes:
            r[i] = str(v)
        return r

    best = None
    # singles
    singles = []
    for i in feats:
        for v in cands[i]:
            p = pred(apply([(i, v)]))
            singles.append((p, i, v))
            if p < thr:
                s = size(header, stats, i, row[i], v)
                if best is None or s < best[0]:
                    best = (s, [(i, v)], p)
    if best is None:
        # pairs among the most promising columns
        bycol = {}
        for p, i, v in singles:
            if i not in bycol or p < bycol[i][0]:
                bycol[i] = (p, v)
        top = sorted(bycol, key=lambda i: bycol[i][0])[:8]
        for a, b in combinations(top, 2):
            for va in cands[a]:
                for vb in cands[b]:
                    p = pred(apply([(a, va), (b, vb)]))
                    if p < thr:
                        s = (size(header, stats, a, row[a], va)
                             + size(header, stats, b, row[b], vb))
                        if best is None or s < best[0]:
                            best = (s, [(a, va), (b, vb)], p)
    if best is None:
        # greedy fallback
        chosen = []
        r = list(row)
        used = set()
        p = base
        for _ in range(6):
            opt = None
            for i in feats:
                if i in used:
                    continue
                for v in cands[i]:
                    t = list(r)
                    t[i] = str(v)
                    q = pred(t)
                    if opt is None or q < opt[0]:
                        opt = (q, i, v)
            if opt is None or opt[0] >= p:
                break
            p, i, v = opt
            r[i] = str(v)
            used.add(i)
            chosen.append((i, v))
            if p < thr:
                break
        best = (0, chosen, p)

    changes = {}
    for i, v in best[1]:
        changes[header[i]] = fmt(header, i, v)
        print(f"Change {header[i]}: {row[i].strip()} -> {changes[header[i]]}")
    if best[1]:
        status = "gets out of" if best[2] < thr else "moves toward leaving"
        print(f"Estimated risk after change: {best[2]:.3f} ({status} the riskiest quarter).")
    else:
        print("No helpful change found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
