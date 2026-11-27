import sys
import json

from ask1 import load
from ask2 import build, to_num, guess
from ask5 import analyse, fmt


def known_score(get, row, goals):
    vals = [to_num(get(row, g)) for g in goals]
    if all(v is None for v in vals):
        return None
    return sum(1.0 for v in vals if v is not None and v > 0)


def explain(path, a, b):
    header, rows = load(path)
    goals, feats, X, get = build(header, rows)
    idx = {h: i for i, h in enumerate(header)}
    probs = guess(path, [a, b])
    ps = {}
    for r in (a, b):
        ps[r] = sum(probs.get(str(r), {}).values())
    ks = {r: known_score(get, rows[r], goals) for r in (a, b)}
    sc = {}
    for r in (a, b):
        k = ks[r]
        sc[r] = (k if k is not None else ps[r], ps[r])
    better = "a" if sc[a] >= sc[b] else "b"

    def raw(r, col):
        return get(rows[r], col)

    reasons = []
    seen = set()
    out = analyse(path)
    if out:
        res, base, n = out
        for g, f, lo, hi, ri, ro, k in res:
            va, vb = to_num(raw(a, f)), to_num(raw(b, f))
            if va is None or vb is None or va == vb:
                continue
            ina = lo <= va <= hi
            inb = lo <= vb <= hi
            if ina == inb and len(reasons) >= 2:
                continue
            reasons.append((f, lo, hi, ri, ro, ina, inb))
            seen.add(f)
            if len(reasons) >= 5:
                break
    if len(reasons) < 3:
        spans = []
        for f in feats:
            if f in seen:
                continue
            col = [to_num(get(r, f)) for r in rows]
            col = [v for v in col if v is not None]
            va, vb = to_num(raw(a, f)), to_num(raw(b, f))
            if not col or va is None or vb is None or va == vb:
                continue
            rng = (max(col) - min(col)) or 1.0
            spans.append((abs(va - vb) / rng, f))
        spans.sort(reverse=True)
        for _, f in spans[: 3 - len(reasons)]:
            reasons.append((f, None, None, None, None, None, None))
    return better, ks, ps, reasons, raw


def main():
    path = sys.argv[1]
    nums = [int(x) for x in sys.argv[2:4]]
    a, b = nums[0], nums[1]
    better, ks, ps, reasons, raw = explain(path, a, b)
    win, lose = (a, b) if better == "a" else (b, a)
    print(f"Row {win} is the smellier method (row {a} vs row {b}).")
    for r in (a, b):
        k = ks[r]
        lab = f"known smell labels={k:.0f}" if k is not None else "labels unknown"
        print(f"  row {r}: {lab}, estimated smell score={ps[r]:.2f}")
    print("What drives the difference (metrics to act on):")
    out = []
    for f, lo, hi, ri, ro, ina, inb in reasons:
        va, vb = raw(a, f), raw(b, f)
        if lo is not None:
            print(f"  {f}: row {a}={va}, row {b}={vb}; smell rate {ri:.2f} "
                  f"when in [{fmt(lo)}, {fmt(hi)}] vs {ro:.2f} outside")
        else:
            print(f"  {f}: row {a}={va}, row {b}={vb}")
        out.append({"column": f, "a": va, "b": vb})
    print("To reduce smell, bring these metrics (size, complexity, foreign data access) "
          "toward the values of the less smelly method, e.g. by extracting methods.")
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main()
