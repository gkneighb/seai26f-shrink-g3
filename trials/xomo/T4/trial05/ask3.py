import sys, json
import numpy as np
from scipy.stats import mannwhitneyu
from ask1 import load
from ask2 import tofloat


def compare(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return "SAME", 1.0, 0.0
    if np.all(a == a[0]) and np.all(b == a[0]):
        return "SAME", 1.0, 0.0
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    delta = 2.0 * u / (len(a) * len(b)) - 1.0
    verdict = "DIFFERENT" if (p < 0.05 and abs(delta) >= 0.147) else "SAME"
    return verdict, float(p), float(delta)


def analyse(path):
    header, rows = load(path)
    ri = header.index("RISKS-")
    si = header.index("SCED")
    ci = header.index("coin") if "coin" in header else None
    risk = [tofloat(r[ri]) if ri < len(r) else None for r in rows]
    sced = [tofloat(r[si]) if si < len(r) else None for r in rows]
    sv = [s for s in sced if s is not None]
    med = float(np.median(sv))
    hi, lo = [], []
    for k in range(len(rows)):
        if risk[k] is None or sced[k] is None:
            continue
        (hi if sced[k] > med else lo).append(risk[k])
    named = compare(hi, lo)
    coin = ("SAME", 1.0, 0.0)
    ch = ct = []
    if ci is not None:
        ch, ct = [], []
        for k, r in enumerate(rows):
            if risk[k] is None or ci >= len(r):
                continue
            v = r[ci].strip().lower()
            if v == "heads":
                ch.append(risk[k])
            elif v == "tails":
                ct.append(risk[k])
        coin = compare(ch, ct)
    return med, hi, lo, named, ch, ct, coin


def mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def main():
    path = sys.argv[1]
    med, hi, lo, named, ch, ct, coin = analyse(path)
    print("SCED median: %.4f" % med)
    print("Relaxed half (SCED > median): n=%d, mean RISKS- %.4f" % (len(hi), mean(hi)))
    print("Other rows: n=%d, mean RISKS- %.4f" % (len(lo), mean(lo)))
    print("Mann-Whitney p=%.4g, Cliff's delta=%.3f -> %s" % (named[1], named[2], named[0]))
    if named[0] == "DIFFERENT":
        d = "lower" if mean(hi) < mean(lo) else "higher"
        print("Relaxed-schedule plans carry %s risk; not folklore." % d)
    else:
        print("No real difference in risk; the claim looks like folklore.")
    print("Check, coin heads (n=%d, mean %.4f) vs tails (n=%d, mean %.4f): p=%.4g, delta=%.3f -> %s"
          % (len(ch), mean(ch), len(ct), mean(ct), coin[1], coin[2], coin[0]))
    print("RESULT " + json.dumps({"named": named[0], "coin": coin[0]}))


if __name__ == "__main__":
    main()
