import sys
import json
from ask1 import load
from ask2 import to_float, GOAL, predict_all


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def bill(header, rows, n, preds):
    goal = header.index(GOAL)
    if len(rows[n]) > goal:
        v = to_float(rows[n][goal])
        if v is not None:
            return v, False
    return preds.get(n), True


def explain(header, rows, a, b, maxr=3):
    goal = header.index(GOAL)
    need = [n for n in (a, b)
            if not (len(rows[n]) > goal and to_float(rows[n][goal]) is not None)]
    preds = predict_all(header, rows, need) if need else {}
    va, est_a = bill(header, rows, a, preds)
    vb, est_b = bill(header, rows, b, preds)
    if va is None or vb is None:
        va = va if va is not None else 0.0
        vb = vb if vb is not None else 0.0
    better = "a" if va <= vb else "b"

    ys = {}
    for n, r in enumerate(rows):
        if len(r) > goal:
            y = to_float(r[goal])
            if y is not None:
                ys[n] = y
    scored = []
    for i, h in enumerate(header):
        if i == goal or h.endswith("X"):
            continue
        if i >= len(rows[a]) or i >= len(rows[b]):
            continue
        sa, sb = rows[a][i].strip(), rows[b][i].strip()
        if sa == sb or sa == "?" or sb == "?" or sa == "" or sb == "":
            continue
        fa, fb = to_float(sa), to_float(sb)
        if fa is None or fb is None:
            continue
        xs, yy = [], []
        for n, y in ys.items():
            if i < len(rows[n]):
                x = to_float(rows[n][i])
                if x is not None:
                    xs.append(x)
                    yy.append(y)
        if not xs:
            continue
        m = sum(xs) / len(xs)
        sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5 or 1.0
        c = corr(xs, yy)
        # does the difference point toward the better row?
        direction = (fa - fb) * c  # positive => a higher x, higher bill
        a_better = va <= vb
        helps = (direction < 0) == a_better if direction != 0 else False
        score = abs(c) * abs(fa - fb) / sd
        scored.append((helps, score, h, rows[a][i], rows[b][i], c))
    scored.sort(key=lambda t: (-t[0], -t[1]))
    chosen = [s for s in scored if s[0]][:maxr]
    if not chosen:
        chosen = scored[:maxr]
    return better, va, vb, est_a, est_b, chosen


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, va, vb, ea, eb, chosen = explain(header, rows, a, b)
    print(f"Row a ({a}): bill = {va:.4f}" + (" (estimated from similar past runs)" if ea else ""))
    print(f"Row b ({b}): bill = {vb:.4f}" + (" (estimated from similar past runs)" if eb else ""))
    win = a if better == "a" else b
    print(f"Launch row {win} ({better}): it has the lower expected training bill.")
    print("Settings that differ and drive the gap:")
    reasons = []
    for _, _, h, xa, xb, c in chosen:
        print(f"- {h}: a={xa}, b={xb} (correlation with bill {c:+.2f})")
        reasons.append({"column": h, "a": xa, "b": xb})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
