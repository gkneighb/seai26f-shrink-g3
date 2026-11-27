import sys, json
from ezr import Tbl, csv, Num


def load(path):
    return Tbl(csv(path))


def predict(t, row, pool, k=7):
    ds = sorted(((t.distx(row, r), r) for r in pool),
                key=lambda p: p[0])[:k]
    ws = [(1.0 / (d + 0.05), r) for d, r in ds]
    tot = sum(w for w, _ in ws)
    return [sum(w * r[y.at] for w, r in ws) / tot for y in t.cols.y]


def cost(c, a, b):
    if isinstance(c, Num) and not isinstance(a, str) and not isinstance(b, str):
        return abs(c.norm(a) - c.norm(b))
    return 1.0


def candidates(t, row, clean):
    out = []
    for c in t.cols.x:
        vals = sorted({r[c.at] for r in clean if r[c.at] != "?"},
                      key=lambda v: (str(type(v)), v))
        if len(vals) > 12:
            vals = [vals[int(i * (len(vals) - 1) / 11)] for i in range(12)]
        for v in vals:
            if v != row[c.at]:
                out.append((c, v))
    return out


def main(argv):
    t = load(argv[1])
    k = int(argv[2])
    names = t.cols.names
    row = t.rows[k]
    ys = t.cols.y
    lab = [r for i, r in enumerate(t.rows) if i != k
           and all(r[y.at] != "?" for y in ys)]
    if all(row[y.at] == 0 for y in ys):
        print("Row %d is not flagged; no change needed." % k)
        print("RESULT " + json.dumps({"changes": {}}))
        return
    near = sorted(lab, key=lambda r: t.distx(row, r))
    clean = [r for r in near if all(r[y.at] == 0 for y in ys)]
    pool = near[:300] + clean[:100]
    seen = set()
    pool = [r for r in pool if not (id(r) in seen or seen.add(id(r)))]
    cands = candidates(t, row, clean[:200])
    cur = list(row)
    changes = {}
    for _ in range(6):
        best = None
        base = max(predict(t, cur, pool))
        for c, v in cands:
            if c.at in changes:
                continue
            nr = list(cur)
            nr[c.at] = v
            s = max(predict(t, nr, pool))
            cs = cost(c, cur[c.at], v)
            ok = s < 0.5
            key = (0 if ok else 1, cs if ok else s, cs)
            if best is None or key < best[0]:
                best = (key, c, v, s)
        if best is None or best[3] >= base and best[0][0] == 1:
            break
        _, c, v, s = best
        cur[c.at] = v
        changes[c.at] = v
        if s < 0.5:
            break
    out = {names[a]: v for a, v in changes.items()}
    print("Row %d is flagged (%s)." % (k, ", ".join(
        "%s=%s" % (y.name, row[y.at]) for y in ys)))
    if out:
        print("Smallest change that un-flags it:")
        for a, v in changes.items():
            print("  %s: %s -> %s" % (names[a], row[a], v))
    else:
        print("No change found that un-flags it.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main(sys.argv)
