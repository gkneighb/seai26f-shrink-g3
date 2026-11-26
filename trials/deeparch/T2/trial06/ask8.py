import sys
import json
from itertools import combinations
from ask1 import load
from ask2 import to_float, GOAL
from ask7 import features, predict
from ask3 import median


def fmt(v):
    return int(v) if v == int(v) else v


def main():
    header, rows = load(sys.argv[1])
    t = int(sys.argv[2])
    goal = header.index(GOAL)
    feats = [i for i, h in enumerate(header) if i != goal and not h.endswith("X")]
    norm = features(header, rows)
    ys = {}
    for n, r in enumerate(rows):
        if len(r) > goal:
            v = to_float(r[goal])
            if v is not None:
                ys[n] = v
    med = median(list(ys.values()))
    known = {n: v for n, v in ys.items() if n != t}
    cur = ys[t] if t in ys else predict(norm[t], known, norm)
    print(f"Median bill: {med:.4f}; row {t} bill: {cur:.4f}"
          + ("" if t in ys else " (estimated)"))
    if cur <= med:
        print("Row is already at or under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    nf = len(feats)
    stats = []
    cands = []
    for j, i in enumerate(feats):
        col = [to_float(r[i]) for r in rows if i < len(r)]
        col = [x for x in col if x is not None]
        m = sum(col) / len(col) if col else 0.0
        sd = (sum((x - m) ** 2 for x in col) / len(col)) ** 0.5 if col else 1.0
        sd = sd if sd > 0 else 1.0
        stats.append((m, sd))
        cv = to_float(rows[t][i]) if i < len(rows[t]) else None
        vals = sorted(set(col))
        cands.append([(v, abs((v - cv) / sd) if cv is not None else 1.0)
                      for v in vals if v != cv])

    base = list(norm[t])

    def pred_with(chg):
        x = list(base)
        for j, v in chg:
            x[j] = (v - stats[j][0]) / stats[j][1]
        return predict(x, known, norm)

    best = None
    for size in (1, 2):
        for cols in combinations(range(nf), size):
            if size == 1:
                combos = [[(cols[0], v, c)] for v, c in cands[cols[0]]]
            else:
                combos = [[(cols[0], v1, c1), (cols[1], v2, c2)]
                          for v1, c1 in cands[cols[0]] for v2, c2 in cands[cols[1]]]
            for combo in combos:
                cost = sum(c for _, _, c in combo)
                if best is not None and cost >= best[0]:
                    continue
                p = pred_with([(j, v) for j, v, _ in combo])
                if p < med:
                    best = (cost, combo, p)
        if best:
            break
    if best is None:
        # fallback: largest predicted reduction from a single change
        fb = None
        for j in range(nf):
            for v, c in cands[j]:
                p = pred_with([(j, v)])
                if fb is None or p < fb[0]:
                    fb = (p, [(j, v, c)])
        if fb is None:
            print("No change found.")
            print("RESULT " + json.dumps({"changes": {}}))
            return
        best = (0, fb[1], fb[0])
        print("No change reached the median in the model; giving the best single change.")
    changes = {}
    for j, v, _ in best[1]:
        changes[header[feats[j]]] = fmt(v)
    print("Smallest knob change predicted to get under the typical bill:")
    for j, v, _ in best[1]:
        i = feats[j]
        print(f"- {header[i]}: {rows[t][i]} -> {fmt(v)}")
    print(f"Predicted bill after change: {best[2]:.4f} (median {med:.4f})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
