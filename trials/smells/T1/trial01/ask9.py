import sys, csv, json, math, statistics


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def feature_cols(header):
    cols = []
    for i, h in enumerate(header):
        if not h or h[0].islower():
            continue
        if h.endswith("X") or h.endswith("+") or h.endswith("-"):
            continue
        cols.append(i)
    return cols


def tonum(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        low = s.lower()
        if low in ("true", "false"):
            return 1.0 if low == "true" else 0.0
        return None


def scores(header, rows):
    cols = feature_cols(header)
    data = [[tonum(r[i]) if i < len(r) else None for i in cols] for r in rows]
    n = len(rows)
    contrib = [[0.0] * len(cols) for _ in range(n)]
    for j in range(len(cols)):
        vals = [d[j] for d in data if d[j] is not None]
        if len(vals) < 2:
            continue
        med = statistics.median(vals)
        mad = statistics.median([abs(v - med) for v in vals]) * 1.4826
        if mad == 0:
            mad = sum(abs(v - med) for v in vals) / len(vals) * 1.2533
        if mad == 0:
            mad = statistics.pstdev(vals)
        if mad == 0:
            continue
        for k in range(n):
            v = data[k][j]
            if v is not None:
                contrib[k][j] = math.log1p(abs(v - med) / mad)
    return cols, [sum(c) for c in contrib], contrib


def main():
    header, rows = load(sys.argv[1])
    cols, sc, contrib = scores(header, rows)
    order = sorted(range(len(rows)), key=lambda k: -sc[k])
    top = order[:5]
    print("Methods least like the rest of the codebase (robust per-column deviation from median):")
    for k in top:
        parts = sorted(range(len(cols)), key=lambda j: -contrib[k][j])[:4]
        why = ", ".join("%s=%s" % (header[cols[j]], rows[k][cols[j]]) for j in parts)
        print("row %d score %.2f; most unusual: %s" % (k, sc[k], why))
    print("These are candidates for generated or atypical code; inspect them manually.")
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    for k in extra:
        if 0 <= k < len(rows):
            print("requested row %d score %.2f" % (k, sc[k]))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
