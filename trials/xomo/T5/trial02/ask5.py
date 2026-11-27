import sys, math
from ezr import csv, Tbl, thing


def load(file):
    rows = list(csv(file))
    names = rows[0]
    data = rows[1:]
    hdr = []
    for j, n in enumerate(names):
        vals = [r[j] for r in data if j < len(r) and r[j] != "?"]
        if n[:1].isupper() and any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in vals):
            n = n[:1].lower() + n[1:]
        hdr.append(n)
    return names, [hdr] + data


def candidates(vals):
    u = sorted(set(vals))
    if len(u) <= 12:
        cuts = u
    else:
        cuts = sorted(set(u[int(len(u) * k / 10)] for k in range(10)) | {u[-1]})
    return u, cuts


def best_for_col(xs, bad, base, minn):
    present = [(x, b) for x, b in zip(xs, bad) if x != "?"]
    if not present:
        return None
    vals = [x for x, _ in present]
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
    u, cuts = candidates(vals)
    if len(u) < 2:
        return None
    conds = []
    if numeric:
        for i, a in enumerate(cuts):
            for b in cuts[i:]:
                if a == u[0] and b == u[-1]:
                    continue
                conds.append((a, b))
    else:
        conds = [(v, v) for v in u]
    best = None
    for a, b in conds:
        if numeric:
            sel = [bd for x, bd in present if a <= x <= b]
        else:
            sel = [bd for x, bd in present if x == a]
        n = len(sel)
        if n < minn:
            continue
        p = sum(sel) / n
        score = (p - base) * math.sqrt(n)
        if best is None or score > best[0]:
            best = (score, a, b, p, n, numeric)
    return best


def main(file, picks):
    names, tab_rows = load(file)
    t = Tbl(tab_rows)
    rows = t.rows
    d = [t.disty(r) for r in rows]
    order = sorted(d)
    cut = order[int(len(order) * 2 / 3)]
    bad = [1 if v > cut else 0 for v in d]
    base = sum(bad) / len(bad)
    minn = max(5, len(rows) // 20)
    print("rows", len(rows), "bad (worst third by distance to heaven)", sum(bad),
          "base rate %.2f" % base)
    if picks:
        for k in picks:
            if 0 <= k < len(rows):
                print("row", k, "disty %.3f" % d[k], "bad" if bad[k] else "ok")
    found = []
    for c in t.cols.x:
        xs = [r[c.at] for r in rows]
        b = best_for_col(xs, bad, base, minn)
        if b and b[0] > 0:
            found.append((b, names[c.at]))
    found.sort(key=lambda z: -z[0][0])
    out = []
    for (score, a, b, p, n, numeric), name in found[:6]:
        if a == b:
            out.append({"column": name, "value": a})
            print("%s == %s: %.0f%% bad (n=%d)" % (name, a, 100 * p, n))
        else:
            out.append({"column": name, "lo": a, "hi": b})
            print("%s in %s..%s: %.0f%% bad (n=%d)" % (name, a, b, 100 * p, n))
    import json
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: script.py file.csv [row numbers]")
    main(sys.argv[1], [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()])
