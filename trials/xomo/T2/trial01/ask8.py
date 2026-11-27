import sys
import json
import itertools

from ask1 import load, to_num
from ask2 import feature_indexes, build_features, row_vec, dist


def fmt(x):
    return int(x) if float(x).is_integer() else x


def analyse(header, data, target, k=5):
    ri = header.index("RISKS-")
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    feats = feature_indexes(header, set(goals))
    cols = build_features(header, data, feats)
    risk = {}
    for n, r in enumerate(data):
        x = to_num(r[ri]) if ri < len(r) else None
        if x is not None:
            risk[n] = x
    order = sorted(risk.values(), reverse=True)
    nq = max(1, len(order) // 4)
    cutoff = order[nq - 1]
    vecs = {n: row_vec(data[n], cols) for n in risk if n != target}
    base = row_vec(data[target], cols)

    def predict(v):
        near = sorted((dist(v, vecs[m]), m) for m in vecs)[:k]
        ws = [1.0 / (d + 1e-6) for d, _ in near]
        return sum(w * risk[m] for w, (_, m) in zip(ws, near)) / sum(ws)

    cur = risk.get(target)
    cur_pred = predict(base)
    # candidate single-column moves
    moves = {}
    for i in cols:
        kind, lo, hi = cols[i]
        vals = set()
        for r in data:
            if i < len(r) and r[i].strip() not in ("?", ""):
                vals.add(r[i].strip())
        old = data[target][i].strip() if i < len(data[target]) else "?"
        lst = []
        for s in vals:
            if s == old:
                continue
            if kind == "n":
                x = to_num(s)
                if x is None:
                    continue
                nv = (x - lo) / (hi - lo) if hi > lo else 0.0
                ov = base.get(i)
                mag = abs(nv - ov) if ov is not None else 1.0
                lst.append((mag, nv, fmt(x)))
            else:
                lst.append((1.0, s, s))
        moves[i] = lst

    best = None
    for size in (1, 2):
        for combo in itertools.combinations(list(moves), size):
            for choice in itertools.product(*[moves[i] for i in combo]):
                v = dict(base)
                for i, (_, nv, _) in zip(combo, choice):
                    v[i] = nv
                p = predict(v)
                if p < cutoff:
                    cost = sum(c[0] for c in choice)
                    if best is None or cost < best[0]:
                        best = (cost, combo, choice, p)
        if best:
            break
    changes = {}
    pred = cur_pred
    if best:
        _, combo, choice, pred = best
        for i, c in zip(combo, choice):
            changes[header[i]] = c[2]
    else:
        # fall back: copy the nearest safe plan's differing inputs
        safe = [m for m in vecs if risk[m] < cutoff]
        if safe:
            m = min(safe, key=lambda m: dist(base, vecs[m]))
            for i in cols:
                a = data[target][i].strip()
                b = data[m][i].strip()
                if a != b and b not in ("?", ""):
                    x = to_num(b) if cols[i][0] == "n" else b
                    changes[header[i]] = fmt(x) if cols[i][0] == "n" else b
            pred = risk[m]
    return changes, cur, cutoff, cur_pred, pred


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    header, data = load(sys.argv[1])
    target = int(sys.argv[2])
    changes, cur, cutoff, cur_pred, pred = analyse(header, data, target)
    print(f"Row {target}: RISKS-={cur}. The riskiest quarter starts at RISKS- >= {cutoff}.")
    if changes:
        print("Smallest change found (fewest inputs, smallest move), estimated from "
              "the most similar plans:")
        for c, v in changes.items():
            print(f"  set {c} = {v}")
        print(f"Estimated RISKS- after change: {pred:.3f} (was estimated {cur_pred:.3f}).")
    else:
        print("No change found that gets this plan out of the riskiest quarter.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
