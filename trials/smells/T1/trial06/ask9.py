import csv
import json
import statistics
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def feature_columns(header):
    cols = []
    for i, name in enumerate(header):
        if not name or not name[0].isupper():
            continue
        if name.endswith("X") or name.endswith("+") or name.endswith("-"):
            continue
        cols.append(i)
    return cols


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def scores(header, rows):
    cols = feature_columns(header)
    data = {c: [to_num(r[c]) if c < len(r) else None for r in rows] for c in cols}
    total = [0.0] * len(rows)
    contrib = [dict() for _ in rows]
    for c in cols:
        vals = [v for v in data[c] if v is not None]
        if len(vals) < 2:
            continue
        med = statistics.median(vals)
        scale = 1.4826 * statistics.median([abs(v - med) for v in vals])
        if scale == 0:
            scale = sum(abs(v - med) for v in vals) / len(vals)
        if scale == 0:
            continue
        for i, v in enumerate(data[c]):
            if v is None:
                continue
            z = min(abs(v - med) / scale, 10.0)
            total[i] += z * z
            contrib[i][header[c]] = z
    return total, contrib


def main():
    path = sys.argv[1]
    header, rows = load(path)
    total, contrib = scores(header, rows)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                if p.isdigit() and int(p) < len(rows):
                    sel.append(int(p))
        if sel:
            cand = sel
    ranked = sorted(cand, key=lambda i: -total[i])
    top = ranked[:5]
    print("Strangest methods (robust per-column outlier score; high = unlike the rest):")
    for i in top:
        best = sorted(contrib[i].items(), key=lambda kv: -kv[1])[:3]
        desc = ", ".join(f"{k}={rows[i][header.index(k)]}" for k, _ in best)
        print(f"row {i}: score {total[i]:.1f}; most unusual: {desc}")
    print("Rows with extreme values across many size/complexity columns may be generated code.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
