import sys, json
import numpy as np
from ask1 import load, goal_indices
from ask2 import to_float, predict
from ask4 import goal_vals
import ask5


def in_region(raw, entry):
    if "value" in entry:
        v = entry["value"]
        if isinstance(v, float):
            f = to_float(raw)
            return f is not None and f == v
        return raw == v
    f = to_float(raw)
    return f is not None and entry["lo"] <= f <= entry["hi"]


def explain(path, a, b):
    header, rows = load(path)
    gi = goal_indices(header)
    names = [header[i] for i in gi]
    known = {}
    for n, r in enumerate(rows):
        g = goal_vals(r, gi)
        if g is not None:
            known[n] = g
    vals = {}
    need = []
    for n in (a, b):
        if n in known:
            vals[n] = known[n]
        else:
            need.append(n)
    if need:
        _, guesses = predict(path, need)
        for n in need:
            g = guesses.get(str(n))
            vals[n] = [g[nm] for nm in names] if g else None
    allg = list(known.values())
    G = np.array(allg, dtype=float) if allg else None

    def score(v):
        if v is None or G is None:
            return float("inf")
        lo, hi = G.min(0), G.max(0)
        span = np.where(hi > lo, hi - lo, 1.0)
        nv = (np.array(v) - lo) / span
        return float(np.sqrt((nv ** 2).mean()))

    sa, sb = score(vals[a]), score(vals[b])
    better = "a" if sa <= sb else "b"
    bi, wi = (a, b) if better == "a" else (b, a)

    reasons = []
    lines = []
    for k, i in enumerate(gi):
        rb = rows[bi][i].strip()
        rw = rows[wi][i].strip()
        fb, fw = to_float(rb), to_float(rw)
        if fb is not None and fw is not None and fb < fw:
            reasons.append({"column": header[i], "a": rows[a][i].strip(), "b": rows[b][i].strip()})
            lines.append(f"{header[i]}: plan {better.upper()} has {rb} versus {rw} (lower is better).")
    try:
        _, factors = ask5.analyse(path)
    except Exception:
        factors = []
    for d, e, c in factors:
        col = e["column"]
        i = header.index(col)
        rb = rows[bi][i].strip()
        rw = rows[wi][i].strip()
        if in_region(rw, e) and not in_region(rb, e):
            reasons.append({"column": col, "a": rows[a][i].strip(), "b": rows[b][i].strip()})
            lines.append(f"{col}: plan {better.upper()} has {rb}, the other has {rw}, "
                         f"a setting linked to the worst-quarter plans.")
    return better, sa, sb, lines, reasons


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, sa, sb, lines, reasons = explain(path, a, b)
    print(f"Plan A = row {a}, plan B = row {b}. Distance from ideal (lower is better): "
          f"A={sa:.3f}, B={sb:.3f}.")
    print(f"Plan {better.upper()} is the better plan. Reasons:")
    for l in lines:
        print("  - " + l)
    if not lines:
        print("  - The plans do not differ clearly on any goal or risk factor.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
