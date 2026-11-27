import sys
import json

from ask1 import load, goal_columns, to_num
from ask2 import feature_columns, is_numeric, build_ranges, distance, cell


def predict(header, row, data, train, feats, ranges, k=5):
    dists = sorted((distance(header, row, data[t], feats, ranges), t) for t in train)[:k]
    return dists


def analyse(path, target):
    header, data = load(path)
    ri = header.index("RISKS-")
    known = [r for r in range(len(data)) if to_num(cell(data[r], ri)) is not None]
    risks = sorted((to_num(data[r][ri]) for r in known), reverse=True)
    nq = max(1, len(risks) // 4)
    cutoff = risks[nq - 1]
    feats = [i for i in feature_columns(header) if header[i] != "DATA"]
    train = [r for r in known if r != target]
    ranges = build_ranges(header, data, feats, train)
    rv = {r: to_num(data[r][ri]) for r in known}

    def pred(row):
        nn = predict(header, row, data, train, feats, ranges)
        w = [1.0 / (d + 1e-6) for d, _ in nn]
        return sum(wi * rv[t] for wi, (_, t) in zip(w, nn)) / sum(w)

    row = list(data[target])
    p0 = pred(row)
    actual = rv.get(target)
    cur = actual if actual is not None else p0
    if cur < cutoff:
        return header, cutoff, cur, {}, cur, True

    cands = {}
    for i in feats:
        vals = sorted({cell(data[r], i) for r in train} - {"?", ""})
        if is_numeric(header[i]):
            vals = sorted(vals, key=lambda s: to_num(s) or 0.0)
        cands[i] = vals

    def cost(i, old, new):
        if is_numeric(header[i]):
            fo, fn = to_num(old), to_num(new)
            lo, hi = ranges.get(i, (0, 1))
            if fo is None:
                return 1.0
            return abs(fo - fn) / (hi - lo) if hi > lo else 0.0
        return 1.0

    changes = {}
    cur_row = row
    cur_pred = p0
    for _ in range(4):
        best_ok = None
        best_any = None
        for i in feats:
            if i in changes:
                continue
            old = cell(cur_row, i)
            for v in cands[i]:
                if v == old:
                    continue
                nr = list(cur_row)
                while len(nr) <= i:
                    nr.append("?")
                nr[i] = v
                p = pred(nr)
                c = cost(i, old, v)
                if p < cutoff and (best_ok is None or c < best_ok[0]):
                    best_ok = (c, i, v, p, nr)
                if best_any is None or p < best_any[0]:
                    best_any = (p, i, v, nr)
        if best_ok:
            _, i, v, p, nr = best_ok
            changes[i] = v
            return header, cutoff, cur, changes, p, False
        if best_any is None:
            break
        p, i, v, nr = best_any
        changes[i] = v
        cur_row = nr
        cur_pred = p
    return header, cutoff, cur, changes, cur_pred, False


def num(s):
    f = to_num(s)
    if f is None:
        return s
    return int(f) if f == int(f) else f


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    target = int(sys.argv[2])
    header, cutoff, cur, changes, newp, already = analyse(sys.argv[1], target)
    out = {}
    if already:
        print(f"Row {target} has RISKS- {cur:.3f}, below the riskiest-quarter cutoff {cutoff:.3f}; no change needed.")
    else:
        print(f"Row {target} has RISKS- {cur:.3f}; the riskiest quarter starts at {cutoff:.3f}.")
        header_row = None
        _, data = load(sys.argv[1])
        for i, v in changes.items():
            out[header[i]] = num(v)
            print(f"  change {header[i]}: {data[target][i]} -> {v}")
        if newp < cutoff:
            print(f"Estimated RISKS- after change (nearest neighbours): {newp:.3f}, out of the riskiest quarter.")
        else:
            print(f"Best found estimate {newp:.3f} still not clearly below the cutoff; this is the most helpful change found.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
