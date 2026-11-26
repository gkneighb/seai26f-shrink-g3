import sys
import json
from ask1 import load
from ask2 import feature_indices, is_num_col, tofloat


def fmt(header, i, s):
    if is_num_col(header[i]):
        f = tofloat(s)
        if f is not None:
            return int(f) if f == int(f) else f
    return s


def make(header, rows, valid):
    fi = feature_indices(header)
    lo, hi = {}, {}
    for i in fi:
        if is_num_col(header[i]):
            v = [tofloat(r[i]) for r in rows if i < len(r)]
            v = [x for x in v if x is not None]
            if v:
                lo[i], hi[i] = min(v), max(v)

    def dist(a, b):
        t = 0.0
        for i in fi:
            x = a[i] if i < len(a) else "?"
            y = b[i] if i < len(b) else "?"
            if is_num_col(header[i]):
                fx, fy = tofloat(x), tofloat(y)
                if fx is None or fy is None:
                    d = 0.5
                else:
                    d = abs(fx - fy) / ((hi[i] - lo[i]) or 1.0)
            else:
                d = 0.5 if (x == "?" or y == "?") else (0.0 if x == y else 1.0)
            t += d * d
        return t ** 0.5

    def size(i, a, b):
        if is_num_col(header[i]):
            fx, fy = tofloat(a), tofloat(b)
            if fx is None or fy is None:
                return 1.0
            return abs(fx - fy) / ((hi[i] - lo[i]) or 1.0)
        return 1.0

    def pred(row, skip, k=5):
        ds = sorted((dist(row, rows[n]), n) for n in valid if n != skip)[:k]
        ws = [1.0 / (d + 1e-6) for d, _ in ds]
        return sum(w * valid[n] for w, (_, n) in zip(ws, ds)) / sum(ws)

    return fi, dist, size, pred


def analyse(header, rows, target):
    ri = header.index("RISKS-")
    valid = {}
    for n, r in enumerate(rows):
        v = tofloat(r[ri]) if ri < len(r) else None
        if v is not None:
            valid[n] = v
    ranked = sorted(valid, key=lambda n: (-valid[n], n))
    nb = max(1, int(len(ranked) * 0.25))
    thr = valid[ranked[nb - 1]]
    fi, dist, size, pred = make(header, rows, valid)
    row = list(rows[target])
    cur = valid.get(target)
    info = {"thr": thr, "risk": cur, "in_top": cur is not None and cur >= thr}
    base = pred(row, target)
    info["base"] = base
    singles = []
    for i in fi:
        vals = set(r[i] for r in rows if i < len(r) and r[i] not in ("?", ""))
        for v in vals:
            if i < len(row) and v == row[i]:
                continue
            nr = list(row)
            nr[i] = v
            p = pred(nr, target)
            singles.append((size(i, row[i], v), p, i, v))
    ok = [s for s in singles if s[1] < thr]
    if ok:
        ok.sort(key=lambda s: (s[0], s[1], s[2]))
        s = ok[0]
        return {header[s[2]]: fmt(header, s[2], s[3])}, s[1], info
    # greedy multi-change
    nr = list(row)
    changes = {}
    used = set()
    p = base
    for _ in range(len(fi)):
        best = None
        for i in fi:
            if i in used:
                continue
            vals = set(r[i] for r in rows if i < len(r) and r[i] not in ("?", ""))
            for v in vals:
                if v == nr[i]:
                    continue
                t = list(nr)
                t[i] = v
                q = pred(t, target)
                sc = (q, size(i, row[i], v))
                if best is None or sc < best[0]:
                    best = (sc, i, v, q)
        if best is None:
            break
        _, i, v, q = best
        nr[i] = v
        used.add(i)
        changes[header[i]] = fmt(header, i, v)
        p = q
        if p < thr:
            break
    return changes, p, info


def main():
    header, rows = load(sys.argv[1])
    target = int(sys.argv[2])
    changes, p, info = analyse(header, rows, target)
    print("Row %d: RISKS- = %s; riskiest quarter starts at RISKS- >= %.4f" %
          (target, info["risk"], info["thr"]))
    if not info["in_top"]:
        print("This row is not in the riskiest quarter by its recorded risk.")
    if changes:
        print("Smallest change found (estimated from the most similar plans):")
        for k, v in changes.items():
            print("  set %s to %s (was %s)" % (k, v, rows[target][header.index(k)]))
        print("Estimated RISKS- after change: %.4f (was about %.4f)" % (p, info["base"]))
    else:
        print("No change found that lowers the estimated risk below the cutoff.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
