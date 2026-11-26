import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[0], rows[1:]


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def analyse(path, a, b):
    header, rows = load(path)
    header = [h.strip() for h in header]
    ra, rb = rows[a], rows[b]
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    stats = {}
    for i in goals:
        vals = [num(r[i]) for r in rows if i < len(r) and num(r[i]) is not None]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
        stats[i] = (lo, hi if hi > lo else lo + 1.0)

    def norm(i, v):
        lo, hi = stats[i]
        return (v - lo) / (hi - lo)

    sa = sb = 0.0
    n = 0
    detail = []
    for i in goals:
        va, vb = num(ra[i]), num(rb[i])
        if va is None or vb is None:
            continue
        sa += norm(i, va)
        sb += norm(i, vb)
        n += 1
        detail.append((i, va, vb))
    better = "a" if sa <= sb else "b"
    print(f"Comparing plan A (row {a}) with plan B (row {b}); all goals are minimised (lower is better).")
    reasons = []
    for i, va, vb in detail:
        name = header[i]
        if va == vb:
            print(f"- {name}: tied at {ra[i]}")
            continue
        a_wins = va < vb
        winner_is_better = (a_wins and better == "a") or (not a_wins and better == "b")
        pct = abs(va - vb) / max(abs(va), abs(vb), 1e-12) * 100
        lower = "A" if a_wins else "B"
        print(f"- {name}: A={ra[i]}, B={rb[i]}; plan {lower} is lower by {pct:.0f}%"
              + ("" if winner_is_better else " (a trade-off against the recommended plan)"))
        if winner_is_better:
            reasons.append({"column": name, "a": ra[i], "b": rb[i]})
    if not reasons and detail:
        i = detail[0][0]
        reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
    print(f"Overall, on normalised goals plan {better.upper()} scores better "
          f"(A={sa:.3f}, B={sb:.3f}, lower is better).")
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    res = analyse(path, a, b)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
