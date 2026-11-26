import sys, csv, json, statistics


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def score_rows(header, rows):
    goal = header.index("Aws-theano-")
    feats = [i for i, h in enumerate(header)
             if i != goal and not h.endswith("X")]
    y = []
    for row in rows:
        try:
            y.append(float(row[goal]))
        except (ValueError, IndexError):
            y.append(None)
    valid = [i for i, v in enumerate(y) if v is not None]
    n = len(rows)
    mu = statistics.median(y[i] for i in valid)
    eff = {c: {} for c in feats}
    k = 2.0

    def pred(i):
        p = mu
        for c in feats:
            if rows[i][c] != "?":
                p += eff[c].get(rows[i][c], 0.0)
        return p

    for _ in range(30):
        for c in feats:
            sums, cnt = {}, {}
            for i in valid:
                v = rows[i][c]
                if v == "?":
                    continue
                r = y[i] - (pred(i) - eff[c].get(v, 0.0))
                sums.setdefault(v, []).append(r)
            new = {}
            for v, rs in sums.items():
                new[v] = statistics.median(rs) * len(rs) / (len(rs) + k)
            eff[c] = new
    res = {i: y[i] - pred(i) for i in valid}
    med = statistics.median(res.values())
    mad = statistics.median(abs(r - med) for r in res.values()) or 1e-9
    scores = {i: abs(res[i] - med) / (1.4826 * mad) for i in valid}
    return scores, res


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores, res = score_rows(header, rows)
    order = sorted(scores, key=lambda i: -scores[i])
    top = order[:5]
    print("Rows whose bill fits their settings worst (robust z-score of residual from an additive model):")
    for i in top:
        print(f"row {i}: score {scores[i]:.2f}, residual {res[i]:.4g}")
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            try:
                i = int(a)
                print(f"row {i}: score {scores.get(i, float('nan')):.2f}")
            except ValueError:
                pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
