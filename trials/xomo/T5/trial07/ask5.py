import sys, json, math
from ezr import Tbl, csv, Sym, the


def load(path, picks):
    t = Tbl(csv(path))
    rows = t.rows
    if picks:
        rows = [rows[i] for i in picks if 0 <= i < len(rows)]
    return t, rows


def score(inn, bad_flags, base):
    n = len(inn)
    if n < 3 or n >= len(bad_flags):
        return -1
    p = sum(bad_flags[i] for i in inn) / n
    return (p - base) * math.sqrt(n), p


def candidates(c, rows):
    vals = [r[c.at] for r in rows if r[c.at] != "?"]
    if isinstance(c, Sym):
        for v in sorted(set(vals), key=str):
            yield v, None, lambda x, v=v: x == v
        return
    d = sorted(set(vals))
    if len(d) > 12:
        sv = sorted(vals)
        d = sorted(set(sv[min(len(sv) - 1, k * len(sv) // 12)] for k in range(12)) | {sv[-1]})
    for i in range(len(d)):
        for j in range(i, len(d)):
            if i == 0 and j == len(d) - 1:
                continue
            yield d[i], d[j], lambda x, a=d[i], b=d[j]: a <= x <= b


def main():
    path = sys.argv[1]
    picks = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    t, rows = load(path, picks)
    ys = [t.disty(r) for r in rows]
    cut = sorted(ys)[int(len(ys) * 2 / 3)]
    bad = [1 if y > cut else 0 for y in ys]
    base = sum(bad) / len(bad)
    print("rows:", len(rows), "bad (worst third by distance to heaven):", sum(bad))
    found = []
    for c in t.cols.x:
        best = None
        for lo, hi, f in candidates(c, rows):
            inn = [i for i, r in enumerate(rows) if r[c.at] != "?" and f(r[c.at])]
            s = score(inn, bad, base)
            if s == -1:
                continue
            if best is None or s[0] > best[0]:
                best = (s[0], s[1], lo, hi)
        if best and best[0] > 0:
            found.append((best[0], best[1], c.name, best[2], best[3]))
    found.sort(key=lambda z: -z[0])
    out = []
    for s, p, name, lo, hi in found[:6]:
        if hi is None:
            out.append({"column": name, "value": lo})
            print("%s = %s: %.0f%% bad (base %.0f%%)" % (name, lo, 100 * p, 100 * base))
        elif lo == hi:
            out.append({"column": name, "value": lo})
            print("%s = %s: %.0f%% bad (base %.0f%%)" % (name, lo, 100 * p, 100 * base))
        else:
            out.append({"column": name, "lo": lo, "hi": hi})
            print("%s in %s..%s: %.0f%% bad (base %.0f%%)" % (name, lo, hi, 100 * p, 100 * base))
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
