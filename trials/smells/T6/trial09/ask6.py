import sys, json
from ask1 import load, score


def main(argv):
    t = load(argv[1])
    names = t.cols.names
    a, b = int(argv[2]), int(argv[3])
    ra, rb = t.rows[a], t.rows[b]
    sa, sb = score(t, names, ra), score(t, names, rb)
    better = "a" if sa <= sb else "b"
    gl = [y.at for y in t.cols.y]

    print("Row a (%d): %s; row b (%d): %s" % (
        a, ", ".join("%s=%s" % (names[g], ra[g]) for g in gl),
        b, ", ".join("%s=%s" % (names[g], rb[g]) for g in gl)))
    print("Distance to heaven: a=%.4f b=%.4f" % (t.disty(ra), t.disty(rb)))
    word = "flagged more strongly (smellier)"
    print("Row %s is the %s." % (better, word))

    diffs = []
    for c in t.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        diffs.append((c.dist(va, vb), c.name, va, vb))
    diffs.sort(key=lambda d: -d[0])
    top = diffs[:5]
    print("Biggest differences the author can act on:")
    for d, n, va, vb in top:
        print("  %s: a=%s b=%s" % (n, va, vb))
    reasons = [{"column": n, "a": va, "b": vb} for _, n, va, vb in top]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
