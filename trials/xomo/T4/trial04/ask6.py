import sys
import json

from ask1 import load, score_rows, to_num


def compare_rows(header, data, a, b):
    cands = list(range(len(data)))
    scores, vals, goals = score_rows(header, data, cands)
    better = "a" if scores[a] <= scores[b] else "b"
    win, lose = (a, b) if better == "a" else (b, a)

    # normalisation ranges per goal over all rows
    reasons = []
    for k, (i, sign) in enumerate(goals):
        col = [vals[r][k] for r in cands if vals[r][k] is not None]
        lo, hi = (min(col), max(col)) if col else (0.0, 1.0)
        span = (hi - lo) if hi > lo else 1.0
        vw, vl = vals[win][k], vals[lose][k]
        if vw is None or vl is None:
            continue
        gain = (vl - vw) * (-sign) * -1 / span
        # gain>0 means winner better: for minimise (sign -1) vw<vl
        gain = (vl - vw) / span if sign < 0 else (vw - vl) / span
        if gain > 0:
            reasons.append((gain, i))
    reasons.sort(key=lambda t: -t[0])
    out = []
    for gain, i in reasons:
        ra = data[a][i].strip() if i < len(data[a]) else "?"
        rb = data[b][i].strip() if i < len(data[b]) else "?"
        out.append({"column": header[i], "a": ra, "b": rb})
    return better, out, scores, goals


def main():
    header, data = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons, scores, goals = compare_rows(header, data, a, b)
    name = {"a": a, "b": b}[better]
    print(f"Plan A (row {a}) distance to ideal: {scores[a]:.4f}; "
          f"plan B (row {b}): {scores[b]:.4f} (lower is better).")
    print(f"Plan {better.upper()} (row {name}) is the better plan, because it is "
          f"closer to the ideal across effort, months, defects and risks.")
    if reasons:
        print("Goals on which it wins (plan A vs plan B):")
        for r in reasons:
            print(f"  {r['column']}: A={r['a']}, B={r['b']}")
    else:
        print("No individual goal clearly favours it.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
