import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def tonum(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        if s.lower() == "true":
            return 1.0
        if s.lower() == "false":
            return 0.0
        return None


def best_range(vals, y):
    """Find the interval maximizing F1 for the smelly class."""
    pairs = [(v, t) for v, t in zip(vals, y) if v is not None]
    if not pairs:
        return None
    total_pos = sum(t for _, t in pairs)
    if total_pos == 0:
        return None
    uniq = sorted(set(v for v, _ in pairs))
    if len(uniq) < 2:
        return None
    if len(uniq) > 25:
        sv = sorted(v for v, _ in pairs)
        cands = sorted(set(sv[int(i * (len(sv) - 1) / 24)] for i in range(25)))
    else:
        cands = uniq
    best = None
    for i, a in enumerate(cands):
        for b in cands[i:]:
            n = k = 0
            for v, t in pairs:
                if a <= v <= b:
                    n += 1
                    k += t
            if n == 0 or k == 0:
                continue
            if n == len(pairs):
                continue
            prec = k / n
            rec = k / total_pos
            f1 = 2 * prec * rec / (prec + rec)
            if best is None or f1 > best[0]:
                best = (f1, a, b, prec, rec, n)
    return best


def analyze(path):
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    y = []
    for r in rows:
        s = 0
        for g in goals:
            v = tonum(r[idx[g]]) if idx[g] < len(r) else None
            if v == 1:
                s = 1
        y.append(s)
    n = len(y)
    pos = sum(y)
    print("Rows: %d, smelly (any of %s): %d (%.1f%%)" % (n, ", ".join(goals), pos, 100.0 * pos / max(n, 1)))
    results = []
    for h in header:
        if h in goals or h.endswith("X") or not h[0].isupper():
            continue
        vals = [tonum(r[idx[h]]) if idx[h] < len(r) else None for r in rows]
        b = best_range(vals, y)
        if b:
            results.append((b[0], h, b))
    results.sort(key=lambda x: -x[0])
    base = pos / max(n, 1)
    factors = []
    print("\nMetrics that best separate smelly methods:")
    for f1, h, b in results[:6]:
        _, a, bb, prec, rec, cnt = b
        print("- %s in [%g, %g]: %d methods, %.0f%% smelly (base %.0f%%), covers %.0f%% of smelly"
              % (h, a, bb, cnt, 100 * prec, 100 * base, 100 * rec))
        if a == bb:
            factors.append({"column": h, "value": a})
        else:
            factors.append({"column": h, "lo": a, "hi": bb})
    return factors


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [rows]")
        return
    factors = analyze(sys.argv[1])
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
