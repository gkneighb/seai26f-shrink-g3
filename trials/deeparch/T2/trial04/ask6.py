import sys
import json
import math

from ask1 import load, to_num
from ask2 import predict

GOAL = "Aws-theano-"


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0, 1.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs) / n)
    sy = math.sqrt(sum((y - my) ** 2 for y in ys) / n)
    if sx == 0 or sy == 0:
        return 0.0, (sx if sx > 0 else 1.0)
    c = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n / (sx * sy)
    return c, sx


def analyze(path, a, b):
    header, rows = load(path)
    gi = header.index(GOAL) if GOAL in header else len(header) - 1
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    goals = [to_num(r[gi]) if gi < len(r) else None for r in rows]
    est = {}
    missing = {n for n in (a, b) if goals[n] is None}
    guesses = predict(path, missing) if missing else {}
    for n in (a, b):
        if goals[n] is not None:
            est[n] = (goals[n], "actual")
        else:
            est[n] = (guesses[str(n)][GOAL], "estimated from similar past runs")
    ca, cb = est[a][0], est[b][0]
    better_is_a = ca <= cb
    bn, wn = (a, b) if better_is_a else (b, a)
    print(f"Row a (row {a}): bill {ca:.4g} ({est[a][1]})")
    print(f"Row b (row {b}): bill {cb:.4g} ({est[b][1]})")
    lo, hi = min(ca, cb), max(ca, cb)
    pct = (hi - lo) / hi * 100 if hi else 0.0
    print(f"Launch row {bn}: it is expected to cost {pct:.1f}% less than row {wn}.")

    cand = []
    for i, h in enumerate(header):
        if i == gi or i in ignore:
            continue
        ra = rows[a][i] if i < len(rows[a]) else "?"
        rb = rows[b][i] if i < len(rows[b]) else "?"
        if ra.strip() == rb.strip():
            continue
        va, vb = to_num(ra), to_num(rb)
        if va is None or vb is None:
            continue
        pairs = [(to_num(r[i]), goals[n]) for n, r in enumerate(rows)
                 if i < len(r) and goals[n] is not None and to_num(r[i]) is not None]
        c, sd = corr([p[0] for p in pairs], [p[1] for p in pairs])
        vbet, vwor = (va, vb) if better_is_a else (vb, va)
        effect = c * (vbet - vwor) / sd
        cand.append((effect, h, ra, rb, c))
    fav = sorted([t for t in cand if t[0] < 0], key=lambda t: t[0])
    chosen = fav[:3]
    if not chosen:
        chosen = sorted(cand, key=lambda t: -abs(t[0]))[:1]
    print("Knobs that differ and push the bill in favour of the chosen config:")
    reasons = []
    for effect, h, ra, rb, c in chosen:
        direction = "higher" if c > 0 else "lower"
        print(f"  {h}: row a = {ra}, row b = {rb} "
              f"(across past runs, {direction} values tend to cost more; corr {c:+.2f})")
        reasons.append({"column": h, "a": ra, "b": rb})
    print("RESULT " + json.dumps({"better": "a" if better_is_a else "b", "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    analyze(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
