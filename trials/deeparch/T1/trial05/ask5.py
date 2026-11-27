import csv
import sys
import json


def load(path, only=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    return header, rows


def conv(v):
    try:
        f = float(v)
        return int(f) if f == int(f) else f
    except Exception:
        return v


def analyze(header, rows):
    goal = None
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal = i
    feats = [i for i, h in enumerate(header)
             if i != goal and not h.endswith("X") and not h[0].isupper()]
    data = []
    for r in rows:
        try:
            y = float(r[goal])
        except Exception:
            continue
        data.append((r, y))
    if not data:
        print("no data")
        return []
    ys = sorted(y for _, y in data)
    thr = ys[int(len(ys) * 0.75)]
    exp = [(r, y) for r, y in data if y >= thr]
    base = len(exp) / len(data)
    mean_all = sum(ys) / len(ys)
    print(f"{len(data)} runs; mean bill {mean_all:.4g}; expensive = bill >= {thr:.4g} "
          f"({len(exp)} runs)")
    remaining = list(exp)
    chosen = []
    used = set()
    for _ in range(6):
        best = None
        for c in feats:
            if c in used:
                continue
            groups = {}
            for r, y in data:
                if r[c] != "?":
                    groups.setdefault(r[c], []).append(y)
            rem_cnt = {}
            for r, y in remaining:
                rem_cnt[r[c]] = rem_cnt.get(r[c], 0) + 1
            for v, g in groups.items():
                n = len(g)
                if n < 3:
                    continue
                k = sum(1 for y in g if y >= thr)
                prec = k / n
                if prec < base * 1.5:
                    continue
                cov = rem_cnt.get(v, 0)
                if cov == 0:
                    continue
                score = cov * prec
                if best is None or score > best[0]:
                    best = (score, c, v, n, prec, sum(g) / n)
        if best is None:
            break
        _, c, v, n, prec, m = best
        used.add(c)
        chosen.append((c, v))
        print(f"{header[c]} = {v}: {n} runs, {prec:.0%} expensive "
              f"(base {base:.0%}), mean bill {m:.4g}")
        remaining = [(r, y) for r, y in remaining if r[c] != v]
    return [{"column": header[c], "value": conv(v)} for c, v in chosen]


def main():
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, only)
    factors = analyze(header, rows)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
