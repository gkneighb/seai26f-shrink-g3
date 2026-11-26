import sys, json
from ezr import Tbl, csv, Num, Sym


def load(path, pick):
    rows = list(csv(path))
    hdr, data = rows[0], rows[1:]
    idx = list(range(len(data)))
    if pick:
        idx = [i for i in pick if 0 <= i < len(data)]
    return hdr, [data[i] for i in idx]


def f1(inb, tot_in, tot_bad):
    if tot_in == 0 or inb == 0:
        return 0, 0
    p, r = inb / tot_in, inb / tot_bad
    return 2 * p * r / (p + r), p


def best_for(col, rows, bad, base):
    n, nb = len(rows), sum(bad)
    pairs = [(r[col.at], b) for r, b in zip(rows, bad) if r[col.at] != "?"]
    best = None
    if isinstance(col, Sym):
        for v in set(p[0] for p in pairs):
            tin = sum(1 for p in pairs if p[0] == v)
            inb = sum(1 for p in pairs if p[0] == v and p[1])
            s, pr = f1(inb, tin, nb)
            if tin >= 5 and pr > base * 1.1 and (best is None or s > best[0]):
                best = (s, {"column": col.name, "value": v})
    else:
        pairs = [p for p in pairs if isinstance(p[0], (int, float))]
        vs = sorted(set(p[0] for p in pairs))
        if len(vs) < 2:
            return None
        k = min(len(vs), 12)
        cuts = sorted(set(vs[int(i * (len(vs) - 1) / (k - 1))] for i in range(k)))
        for a in cuts:
            for b in cuts:
                if b < a:
                    continue
                if a == vs[0] and b == vs[-1]:
                    continue
                tin = inb = 0
                for x, y in pairs:
                    if a <= x <= b:
                        tin += 1
                        inb += y
                s, pr = f1(inb, tin, nb)
                if tin >= 5 and pr > base * 1.1 and (best is None or s > best[0]):
                    best = (s, {"column": col.name, "lo": a, "hi": b})
    return best


def main():
    path = sys.argv[1]
    pick = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    hdr, data = load(path, pick)
    t = Tbl([hdr] + data)
    ds = [t.disty(r) for r in t.rows]
    cut = sorted(ds)[int(len(ds) * 0.75)]
    bad = [d > cut for d in ds]
    base = sum(bad) / max(1, len(bad))
    print("rows:", len(ds), "bad (worst quarter by distance to heaven):", sum(bad))
    found = []
    for c in t.cols.x:
        try:
            b = best_for(c, t.rows, bad, base)
        except Exception:
            b = None
        if b:
            found.append(b)
    found.sort(key=lambda z: -z[0])
    out = [f for _, f in found[:6]]
    print("Bad plans most often share:")
    for s, f in found[:6]:
        if "value" in f:
            print("  %s == %s (score %.2f)" % (f["column"], f["value"], s))
        else:
            print("  %s in %s..%s (score %.2f)" % (f["column"], f["lo"], f["hi"], s))
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
