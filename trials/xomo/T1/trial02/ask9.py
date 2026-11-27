import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if r]
    return header, rows


def parse_columns(header):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        numeric = h[0].isupper()
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            inputs.append((i, numeric))
    return inputs, goals


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def score_rows(header, rows, k=10):
    inputs, goals = parse_columns(header)
    n = len(rows)
    # keep only usable input columns
    cols = []
    for i, numeric in inputs:
        vals = [num(r[i]) if i < len(r) and r[i] != "?" else None for r in rows]
        if numeric:
            ok = [v for v in vals if v is not None]
            if len(ok) < n * 0.5:
                numeric = False
            else:
                lo, hi = min(ok), max(ok)
                if hi == lo:
                    continue
                cols.append((i, True, [None if v is None else (v - lo) / (hi - lo) for v in vals]))
                continue
        sv = [r[i] if i < len(r) and r[i] != "?" else None for r in rows]
        if len(set(v for v in sv if v is not None)) > 1:
            cols.append((i, False, sv))

    gvals = []
    gstd = []
    for g in goals:
        vals = [num(r[g]) if g < len(r) and r[g] != "?" else None for r in rows]
        ok = [v for v in vals if v is not None]
        gvals.append(vals)
        sd = statistics.pstdev(ok) if len(ok) > 1 else 1.0
        gstd.append(sd or 1.0)

    def dist(a, b):
        s, c = 0.0, 0
        for _, numeric, v in cols:
            x, y = v[a], v[b]
            if x is None or y is None:
                continue
            s += abs(x - y) if numeric else (0.0 if x == y else 1.0)
            c += 1
        return s / c if c else 1.0

    scores, details = [], []
    for a in range(n):
        ds = sorted((dist(a, b), b) for b in range(n) if b != a)
        nb = [b for _, b in ds[:k]]
        total = 0.0
        det = {}
        for gi, g in enumerate(goals):
            v = gvals[gi][a]
            ref = [gvals[gi][b] for b in nb if gvals[gi][b] is not None]
            if v is None or not ref:
                continue
            z = abs(v - statistics.median(ref)) / gstd[gi]
            total += z * z
            det[header[g]] = round(z, 2)
        scores.append(total)
        details.append(det)
    return scores, details


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [rows]")
        return
    header, rows = load(sys.argv[1])
    scores, details = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    top = order[:5]
    print("Plans whose goal numbers (effort, months, defects, risks) differ most")
    print("from those of the most similar plans (by inputs):")
    for i in top:
        print(f"  row {i}: score {scores[i]:.2f}, deviations {details[i]}")
    for a in sys.argv[2:]:
        try:
            i = int(a)
            print(f"  row {i}: score {scores[i]:.2f}, deviations {details[i]}")
        except (ValueError, IndexError):
            pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
