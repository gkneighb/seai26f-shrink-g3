import csv
import sys
import math
import json


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    return rows[0], rows[1:]


def tonum(s):
    try:
        return float(s)
    except Exception:
        return None


def analyze(path):
    header, data = load(path)
    header = [h.strip() for h in header]
    n = len(data)
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            inputs.append(i)

    def cell(r, i):
        if i < len(data[r]):
            v = data[r][i].strip()
            return None if v == "?" or v == "" else v
        return None

    # build input features
    feats = []  # (kind, values, scale)
    for i in inputs:
        raw = [cell(r, i) for r in range(n)]
        nums = [tonum(v) if v is not None else None for v in raw]
        numeric = header[i][0].isupper() and all(
            nums[k] is not None for k in range(n) if raw[k] is not None)
        if numeric:
            vals = sorted(v for v in nums if v is not None)
            if not vals:
                continue
            med = vals[len(vals) // 2]
            col = [v if v is not None else med for v in nums]
            lo, hi = min(col), max(col)
            if hi == lo:
                continue
            feats.append(("n", [(v - lo) / (hi - lo) for v in col]))
        else:
            if len(set(raw)) <= 1:
                continue
            feats.append(("s", raw))

    def dist(a, b):
        d = 0.0
        for kind, col in feats:
            if kind == "n":
                d += (col[a] - col[b]) ** 2
            else:
                d += 0.0 if col[a] == col[b] else 1.0
        return d

    D = [[0.0] * n for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            D[a][b] = D[b][a] = dist(a, b)

    k = 5
    scores = [0.0] * n
    detail = [dict() for _ in range(n)]
    for g in goals:
        raw = [tonum(cell(r, g)) if cell(r, g) is not None else None for r in range(n)]
        vals = sorted(v for v in raw if v is not None)
        if len(vals) < k + 2:
            continue
        med = vals[len(vals) // 2]
        col = [v if v is not None else med for v in raw]
        col = [math.log(v + 1) if v >= 0 else v for v in col]
        res = []
        for r in range(n):
            order = sorted((j for j in range(n) if j != r), key=lambda j: D[r][j])[:k]
            pred = sum(col[j] for j in order) / len(order)
            res.append(col[r] - pred)
        mu = sum(res) / n
        sd = math.sqrt(sum((x - mu) ** 2 for x in res) / n) or 1.0
        for r in range(n):
            z = (res[r] - mu) / sd
            scores[r] += z * z
            detail[r][header[g]] = round(z, 2)

    order = sorted(range(n), key=lambda r: -scores[r])
    return order, scores, detail


def main():
    if len(sys.argv) < 2:
        print("usage: script.py data.csv")
        return
    order, scores, detail = analyze(sys.argv[1])
    top = order[:5]
    print("Rows whose goal values (effort, months, defects, risks) fit their plan inputs worst,")
    print("judged by comparing each plan with its most similar plans:")
    for r in top:
        print(f"row {r}: score {scores[r]:.2f}, goal deviations (z) {detail[r]}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
