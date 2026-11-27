import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return [h.strip() for h in header], rows


def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def goal_columns(header):
    out = []
    for i, h in enumerate(header):
        if h[-1:] in "+-" and h[:1].isupper():
            out.append((i, h, h[-1]))
    return out


def analyse(path, ra, rb):
    header, rows = load(path)
    a, b = rows[ra], rows[rb]
    goals = goal_columns(header)
    scores = {"a": [], "b": []}
    detail = []
    for i, name, sign in goals:
        col = [num(r[i]) for r in rows if i < len(r)]
        col = [v for v in col if v is not None]
        va = num(a[i]) if i < len(a) else None
        vb = num(b[i]) if i < len(b) else None
        if not col or va is None or vb is None:
            continue
        lo, hi = min(col), max(col)
        span = (hi - lo) or 1.0
        na, nb = (va - lo) / span, (vb - lo) / span
        if sign == "+":
            na, nb = 1 - na, 1 - nb
        scores["a"].append(na)
        scores["b"].append(nb)
        detail.append((name, a[i].strip(), b[i].strip(), na, nb, va, vb, sign))
    sa = sum(scores["a"]) / max(1, len(scores["a"]))
    sb = sum(scores["b"]) / max(1, len(scores["b"]))
    better = "a" if sa <= sb else "b"
    win_i = 3 if better == "a" else 4
    lose_i = 4 if better == "a" else 3
    wins = [d for d in detail if d[win_i] < d[lose_i]]
    wins.sort(key=lambda d: d[lose_i] - d[win_i], reverse=True)
    losses = [d for d in detail if d[win_i] > d[lose_i]]

    print(f"Comparing plan A (row {ra}) with plan B (row {rb}).")
    print(f"Average normalised goal score (0 best, 1 worst): A={sa:.3f}, B={sb:.3f}")
    print(f"Recommendation: plan {better.upper()} is better.")
    names = {"EFFORT-": "effort", "MONTHS-": "calendar months",
             "DEFECTS-": "predicted defects", "RISKS-": "risk"}
    for d in wins:
        w = d[1] if better == "a" else d[2]
        l = d[2] if better == "a" else d[1]
        print(f"- Plan {better.upper()} has lower {names.get(d[0], d[0])}: {w} versus {l}.")
    for d in losses:
        w = d[1] if better == "a" else d[2]
        l = d[2] if better == "a" else d[1]
        print(f"- Trade-off: plan {better.upper()} is worse on {names.get(d[0], d[0])}: {w} versus {l}.")
    if not wins:
        print("- No goal strictly favours the chosen plan.")
    reasons = [{"column": d[0], "a": d[1], "b": d[2]} for d in wins]
    if not reasons and detail:
        d = min(detail, key=lambda d: abs(d[3] - d[4]))
        reasons = [{"column": d[0], "a": d[1], "b": d[2]}]
    return {"better": better, "reasons": reasons}


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    res = analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
