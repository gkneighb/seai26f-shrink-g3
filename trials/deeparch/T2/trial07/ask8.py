import sys
import json

from ask1 import to_num
from ask2 import build, feature_stats, vectorize, predict


def fmt(v):
    return int(v) if v == int(v) else v


def cands(rows, j, n=12):
    vals = sorted(set(v for v in (to_num(r[j]) if j < len(r) else None for r in rows) if v is not None))
    if len(vals) > n:
        step = (len(vals) - 1) / (n - 1)
        vals = sorted(set(vals[int(round(i * step))] for i in range(n)))
    return vals


def run(path, t):
    header, rows, gi, fidx = build(path)
    stats = feature_stats(rows, fidx)
    ys = sorted(y for y in (to_num(r[gi]) if gi < len(r) else None for r in rows) if y is not None)
    if not ys:
        print("No bills in data.")
        return {}
    n = len(ys)
    med = ys[n // 2] if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2.0
    train = []
    for i, r in enumerate(rows):
        y = to_num(r[gi]) if gi < len(r) else None
        if y is not None and i != t:
            train.append((vectorize(r, fidx, stats), y))
    row = rows[t]
    base = vectorize(row, fidx, stats)
    k = min(5, len(train))
    p0 = predict(train, base, k=k)
    actual = to_num(row[gi]) if gi < len(row) else None
    print(f"Typical (median) bill: {med:.4f}")
    if actual is not None:
        print(f"Row {t}: actual bill {actual:.4f}; model estimate {p0:.4f}")
    else:
        print(f"Row {t}: predicted bill {p0:.4f}")
    cur = []
    for j in fidx:
        v = to_num(row[j]) if j < len(row) else None
        cur.append(stats[j][2] if v is None else v)
    if p0 <= med and (actual is None or actual <= med):
        print("Already at or under the typical bill; no change needed.")
        return {}
    opts = []
    for pos, j in enumerate(fidx):
        mean, sd, _ = stats[j]
        lst = []
        for v in cands(rows, j):
            if v != cur[pos]:
                lst.append((v, abs(v - cur[pos]) / sd, (v - mean) / sd))
        opts.append(lst)

    best = None
    for pos in range(len(fidx)):
        for v, c, z in opts[pos]:
            vec = list(base)
            vec[pos] = z
            p = predict(train, vec, k=k)
            if p < med and (best is None or c < best[0]):
                best = (c, {pos: v}, p)
    if best is None:
        for a in range(len(fidx)):
            for b in range(a + 1, len(fidx)):
                for va, ca, za in opts[a]:
                    for vb, cb, zb in opts[b]:
                        vec = list(base)
                        vec[a] = za
                        vec[b] = zb
                        p = predict(train, vec, k=k)
                        if p < med and (best is None or ca + cb < best[0]):
                            best = (ca + cb, {a: va, b: vb}, p)
    if best is None:
        # greedy fallback
        vec = list(base)
        chosen = {}
        pcur = p0
        for _ in range(len(fidx)):
            step = None
            for pos in range(len(fidx)):
                if pos in chosen:
                    continue
                for v, c, z in opts[pos]:
                    vv = list(vec)
                    vv[pos] = z
                    p = predict(train, vv, k=k)
                    if step is None or p < step[0]:
                        step = (p, pos, v, z)
            if step is None or step[0] >= pcur:
                break
            pcur, pos, v, z = step
            vec[pos] = z
            chosen[pos] = v
            if pcur < med:
                break
        best = (0, chosen, pcur)
    changes = {}
    for pos, v in best[1].items():
        j = fidx[pos]
        changes[header[j]] = fmt(v)
        print(f"Change {header[j]}: {row[j]} -> {fmt(v)}")
    print(f"Estimated bill after change: {best[2]:.4f} (typical {med:.4f})")
    return changes


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row number>")
        return
    ch = run(sys.argv[1], int(sys.argv[2]))
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main()
