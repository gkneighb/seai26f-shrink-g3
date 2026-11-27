import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def roles(header):
    out = []
    for i, h in enumerate(header):
        h = h.strip()
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            out.append((i, "goal"))
        elif h[:1].isupper():
            out.append((i, "num"))
        else:
            out.append((i, "sym"))
    return out


def bin_feature(vals, nbins=5):
    """Make a column categorical; quantile-bin numeric columns with many levels."""
    uniq = set(v for v in vals if v != "?")
    if len(uniq) <= 8:
        return list(vals)
    nums = []
    for v in vals:
        try:
            nums.append(float(v))
        except ValueError:
            nums.append(None)
    good = sorted(x for x in nums if x is not None)
    if len(good) < len(vals) / 2:
        return list(vals)
    cuts = [good[int(len(good) * k / nbins)] for k in range(1, nbins)]
    out = []
    for x in nums:
        if x is None:
            out.append("?")
        else:
            out.append(sum(x >= c for c in cuts))
    return out


def analyse(path):
    header, rows = load(path)
    rl = roles(header)
    goal_idx = [i for i, k in rl if k == "goal"][0]
    feat_idx = [i for i, k in rl if k != "goal"]

    ys, ids = [], []
    for n, row in enumerate(rows):
        try:
            ys.append(float(row[goal_idx]))
            ids.append(n)
        except (ValueError, IndexError):
            pass

    cols = []
    for i in feat_idx:
        vals = [rows[n][i].strip() if i < len(rows[n]) else "?" for n in ids]
        cols.append(bin_feature(vals))

    N = len(ys)
    mu = statistics.median(ys)
    effects = [dict() for _ in cols]
    pred = [mu] * N
    for _ in range(15):
        for c, col in enumerate(cols):
            resid = [ys[k] - (pred[k] - effects[c].get(col[k], 0.0)) for k in range(N)]
            groups = {}
            for k in range(N):
                groups.setdefault(col[k], []).append(resid[k])
            new = {}
            for lv, g in groups.items():
                new[lv] = statistics.median(g) * len(g) / (len(g) + 2.0)
            for k in range(N):
                pred[k] += new[col[k]] - effects[c].get(col[k], 0.0)
            effects[c] = new

    res = [ys[k] - pred[k] for k in range(N)]
    med = statistics.median(res)
    mad = statistics.median(abs(r - med) for r in res) * 1.4826 or 1e-9
    scores = [(abs(res[k] - med) / mad, ids[k], ys[k], pred[k]) for k in range(N)]
    scores.sort(reverse=True)
    return scores, header[goal_idx]


def main():
    path = sys.argv[1]
    scores, gname = analyse(path)
    print("Rows whose %s is least consistent with their settings" % gname)
    print("(additive robust model of settings -> bill; score = robust z of residual)")
    for s, n, y, p in scores[:10]:
        print("row %d: actual %.4g, expected %.4g, score %.2f" % (n, y, p, s))
    if len(sys.argv) > 2:
        want = set()
        for a in sys.argv[2:]:
            try:
                want.add(int(a))
            except ValueError:
                pass
        for s, n, y, p in scores:
            if n in want:
                print("requested row %d: actual %.4g, expected %.4g, score %.2f" % (n, y, p, s))
    top = [n for _, n, _, _ in scores[:5]]
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
