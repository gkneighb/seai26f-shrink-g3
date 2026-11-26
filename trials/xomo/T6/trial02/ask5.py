import sys, json
from ezr import Tbl, csv, Num


def load(path):
    return Tbl(csv(path))


def split(t, idxs=None):
    cand = range(len(t.rows)) if idxs is None else idxs
    scored = []
    for i in cand:
        if i < 0 or i >= len(t.rows):
            continue
        r = t.rows[i]
        if any(r[y.at] == "?" for y in t.cols.y):
            continue
        scored.append((t.disty(r), i))
    scored.sort()
    n = len(scored)
    k = max(1, n // 4)
    bad = [t.rows[i] for _, i in scored[n - k:]]
    good = [t.rows[i] for _, i in scored[:n - k]]
    return bad, good


def score(nb, ng, B, G):
    return nb / (B or 1) - ng / (G or 1)


def best_for(c, bad, good, minn):
    B, G = len(bad), len(good)
    best = None
    if isinstance(c, Num):
        vals = sorted({r[c.at] for r in bad + good if r[c.at] != "?"})
        if not vals:
            return None
        if len(vals) > 20:
            vals = sorted({vals[int(j * (len(vals) - 1) / 19)] for j in range(20)})
        bx = [r[c.at] for r in bad if r[c.at] != "?"]
        gx = [r[c.at] for r in good if r[c.at] != "?"]
        for a in range(len(vals)):
            for b in range(a, len(vals)):
                lo, hi = vals[a], vals[b]
                nb = sum(1 for x in bx if lo <= x <= hi)
                ng = sum(1 for x in gx if lo <= x <= hi)
                if nb + ng < minn:
                    continue
                s = score(nb, ng, B, G)
                if best is None or s > best[0]:
                    best = (s, {"column": c.name, "lo": lo, "hi": hi}, nb, ng)
    else:
        vals = {r[c.at] for r in bad + good if r[c.at] != "?"}
        for v in vals:
            nb = sum(1 for r in bad if r[c.at] == v)
            ng = sum(1 for r in good if r[c.at] == v)
            if nb + ng < minn:
                continue
            s = score(nb, ng, B, G)
            if best is None or s > best[0]:
                best = (s, {"column": c.name, "value": v}, nb, ng)
    return best


def analyse(t, idxs=None):
    bad, good = split(t, idxs)
    minn = max(3, int(0.05 * (len(bad) + len(good))))
    found = []
    for c in t.cols.x:
        b = best_for(c, bad, good, minn)
        if b and b[0] > 0:
            found.append(b)
    found.sort(key=lambda z: -z[0])
    return bad, good, found[:6]


def main(argv):
    t = load(argv[1])
    idxs = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    bad, good, found = analyse(t, idxs)
    print("Bad plans = worst quarter by distance to heaven over %s (%d bad, %d other)."
          % (", ".join(y.name for y in t.cols.y), len(bad), len(good)))
    print("What bad plans have in common (most important first):")
    for s, f, nb, ng in found:
        if "value" in f:
            cond = "%s == %s" % (f["column"], f["value"])
        else:
            cond = "%s in %s..%s" % (f["column"], f["lo"], f["hi"])
        print("  %s: %d of %d bad plans vs %d of %d others (score %.2f)"
              % (cond, nb, len(bad), ng, len(good), s))
    print("RESULT " + json.dumps({"factors": [f for _, f, _, _ in found]}))


if __name__ == "__main__":
    main(sys.argv)
