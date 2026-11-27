import sys
import json

from ask1 import load, to_num


def candidates(vals):
    """Yield (lo, hi) ranges over a numeric column."""
    d = sorted(set(vals))
    if len(d) <= 1:
        return []
    out = []
    if len(d) <= 12:
        for v in d:
            out.append((v, v))
    s = sorted(vals)
    n = len(s)
    qs = sorted(set(s[min(n - 1, int(n * i / 20))] for i in range(1, 20)))
    pts = sorted(set([d[0]] + qs + [d[-1]]))
    for t in pts:
        out.append((t, d[-1]))
        out.append((d[0], t))
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            out.append((pts[i], pts[j]))
    return list(set(out))


def analyse(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    feats = [h for h in header if h[:1].isupper() and not h.endswith("+")
             and not h.endswith("-") and not h.endswith("X")]
    data = []
    for r in rows:
        gv = [to_num(r[idx[g]]) if idx[g] < len(r) else None for g in goals]
        if all(v is None for v in gv):
            continue
        smelly = 1 if any(v for v in gv if v) else 0
        data.append((r, smelly))
    total = len(data)
    pos = sum(s for _, s in data)
    if total == 0 or pos == 0:
        return [], total, pos
    base = pos / total
    results = []
    for f in feats:
        i = idx[f]
        pairs = []
        for r, s in data:
            v = to_num(r[i]) if i < len(r) else None
            if v is not None and v == v:
                pairs.append((v, s))
        if len(pairs) < 10:
            continue
        vals = [v for v, _ in pairs]
        best = None
        for lo, hi in candidates(vals):
            cnt = 0
            hit = 0
            for v, s in pairs:
                if lo <= v <= hi:
                    cnt += 1
                    hit += s
            if cnt < max(5, 0.02 * len(pairs)):
                continue
            p = hit / cnt
            rec = hit / pos
            score = (p - base) * (rec ** 0.5)
            if best is None or score > best[0]:
                best = (score, lo, hi, p, rec, cnt)
        if best and best[0] > 0:
            results.append((best, f))
    results.sort(key=lambda x: -x[0][0])
    return results, total, pos


def fmt(x):
    return int(x) if float(x).is_integer() else round(x, 4)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    results, total, pos = analyse(header, rows)
    top = results[:6]
    print(f"{pos} of {total} methods are smelly (Is_LM+ or Is_FE+). "
          "Metric ranges that best separate them:")
    factors = []
    for (score, lo, hi, p, rec, cnt), f in top:
        lo, hi = fmt(lo), fmt(hi)
        if lo == hi:
            factors.append({"column": f, "value": lo})
            desc = f"= {lo}"
        else:
            factors.append({"column": f, "lo": lo, "hi": hi})
            desc = f"in [{lo}, {hi}]"
        print(f"  {f} {desc}: {p:.0%} smelly ({cnt} methods), "
              f"covers {rec:.0%} of smelly methods")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
