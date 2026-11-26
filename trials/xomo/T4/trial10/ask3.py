import sys, json
import numpy as np
from ask1 import load


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def compare(a, b, alpha=0.05, min_delta=0.147):
    """Return (verdict, p, cliff_delta, median_a, median_b)."""
    if len(a) < 2 or len(b) < 2:
        return "SAME", 1.0, 0.0, None, None
    from scipy.stats import mannwhitneyu
    try:
        u, p = mannwhitneyu(a, b, alternative="two-sided")
    except ValueError:
        p, u = 1.0, len(a) * len(b) / 2
    delta = 2 * u / (len(a) * len(b)) - 1
    verdict = "DIFFERENT" if (p < alpha and abs(delta) >= min_delta) else "SAME"
    return verdict, float(p), float(delta), float(np.median(a)), float(np.median(b))


def analyse(path, subset=None):
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    ri = idx["RISKS-"]
    si = idx["SCED"]
    ci = idx.get("coin")
    recs = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        risk = num(r[ri]) if ri < len(r) else None
        if risk is None:
            continue
        sced = num(r[si]) if si < len(r) else None
        coin = r[ci].strip().lower() if ci is not None and ci < len(r) else None
        recs.append((n, risk, sced, coin))

    out = {}
    sc = [x[2] for x in recs if x[2] is not None]
    if sc:
        med = float(np.median(sc))
        hi = [x[1] for x in recs if x[2] is not None and x[2] > med]
        lo = [x[1] for x in recs if x[2] is not None and x[2] <= med]
        out["named"] = compare(hi, lo) + (med, len(hi), len(lo))
    else:
        out["named"] = ("SAME", 1.0, 0.0, None, None, None, 0, 0)
    h = [x[1] for x in recs if x[3] == "heads"]
    t = [x[1] for x in recs if x[3] == "tails"]
    out["coin"] = compare(h, t) + (None, len(h), len(t))
    return out


def main():
    path = sys.argv[1]
    subset = set(int(x) for x in sys.argv[2:]) or None
    res = analyse(path, subset)
    v, p, d, ma, mb, med, n1, n2 = res["named"]
    print("Question: do plans with SCED above its median (relaxed) carry different RISKS- than the rest?")
    print(f"SCED median = {med}; relaxed group n={n1}, other group n={n2}")
    print(f"Median RISKS-: relaxed={ma}, other={mb}")
    print(f"Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f} -> {v}")
    if v == "DIFFERENT":
        print("The relaxed plans really differ in risk" +
              (" (lower)." if d < 0 else " (higher, not lower)."))
    else:
        print("Any gap in risk is within noise; the 'relaxed is safer' claim is not supported.")
    v2, p2, d2, ma2, mb2, _, h, t = res["coin"]
    print(f"Check, coin heads (n={h}) vs tails (n={t}): median RISKS- {ma2} vs {mb2}, "
          f"p={p2:.4g}, delta={d2:.3f} -> {v2}")
    print("RESULT " + json.dumps({"named": v, "coin": v2}))


if __name__ == "__main__":
    main()
