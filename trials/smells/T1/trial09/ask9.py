import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def build(header, rows):
    # numeric columns: first letter upper case, not ending in X, not goals
    cols = []
    for i, h in enumerate(header):
        if not h or not h[0].isupper():
            continue
        if h.endswith("X") or h.endswith("+") or h.endswith("-"):
            continue
        cols.append(i)
    data = []
    for row in rows:
        vals = []
        for i in cols:
            v = row[i].strip() if i < len(row) else "?"
            if v == "?" or v == "":
                vals.append(None)
            else:
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(None)
        data.append(vals)
    return cols, data


def normalize(cols, data):
    stats = []
    for j in range(len(cols)):
        xs = sorted(r[j] for r in data if r[j] is not None)
        if not xs:
            stats.append((0, 1, 0.0))
            continue
        lo, hi = xs[0], xs[-1]
        mean = sum(xs) / len(xs)
        stats.append((lo, hi, mean))
    norm = []
    for r in data:
        nr = []
        for j, v in enumerate(r):
            lo, hi, mean = stats[j]
            if v is None:
                v = mean
            nr.append((v - lo) / (hi - lo) if hi > lo else 0.0)
        norm.append(nr)
    return norm


def score(norm):
    n = len(norm)
    k = len(norm[0]) if n else 0
    med = []
    mad = []
    for j in range(k):
        xs = sorted(r[j] for r in norm)
        m = xs[n // 2]
        d = sorted(abs(x - m) for x in xs)
        med.append(m)
        mad.append(d[n // 2])
    # fallback scale: mean absolute deviation
    scale = []
    for j in range(k):
        if mad[j] > 1e-9:
            scale.append(mad[j] * 1.4826)
        else:
            md = sum(abs(r[j] - med[j]) for r in norm) / n
            scale.append(max(md, 0.02))
    scores = []
    for r in norm:
        s = 0.0
        for j in range(k):
            z = abs(r[j] - med[j]) / scale[j]
            s += math.log1p(z)
        scores.append(s)
    return scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    cols, data = build(header, rows)
    norm = normalize(cols, data)
    scores = score(norm)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    top = order[:5]
    print("Strangest methods (robust distance from the typical method, "
          "over %d numeric features):" % len(cols))
    for i in top:
        r = rows[i]
        feats = []
        for j, c in enumerate(cols):
            pass
        contrib = []
        for j, c in enumerate(cols):
            contrib.append((abs(norm[i][j]), header[c], data[i][j]))
        contrib.sort(reverse=True)
        desc = ", ".join("%s=%s" % (h, v) for _, h, v in contrib[:4])
        print("row %d score %.2f: %s" % (i, scores[i], desc))
    print("Rows that are extreme on many size/complexity metrics at once may be "
          "generated code; review them manually.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
