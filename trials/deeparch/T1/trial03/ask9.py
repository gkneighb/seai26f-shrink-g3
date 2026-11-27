import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def build_features(header, rows, goal_idx):
    feats = []
    for j, name in enumerate(header):
        if j == goal_idx or name.endswith("X"):
            continue
        col = [(r[j].strip() if j < len(r) else "?") for r in rows]
        vals = set(c for c in col if c != "?")
        numeric = name[:1].isupper()
        parsed = None
        try:
            parsed = [float(c) if c != "?" else None for c in col]
        except ValueError:
            parsed = None
        if parsed is not None and (numeric or len(vals) > 20):
            known = sorted(p for p in parsed if p is not None)
            nb = 8
            cuts = [known[int(len(known) * k / nb)] for k in range(1, nb)] if known else []
            codes = []
            for p in parsed:
                if p is None:
                    codes.append("?")
                else:
                    codes.append(sum(1 for c in cuts if p >= c))
            feats.append(codes)
        else:
            feats.append(col)
    return feats


def analyse(path):
    header, rows = load(path)
    goal_idx = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal_idx = i
    y, idx = [], []
    for i, r in enumerate(rows):
        try:
            v = float(r[goal_idx])
            if math.isfinite(v):
                y.append(v)
                idx.append(i)
        except (ValueError, IndexError):
            pass
    feats_all = build_features(header, rows, goal_idx)
    feats = [[f[i] for i in idx] for f in feats_all]
    n = len(y)
    mu = sum(y) / n if n else 0
    res = [v - mu for v in y]
    effects = [dict() for _ in feats]
    k = 2.0
    for _ in range(30):
        for fi, f in enumerate(feats):
            eff = effects[fi]
            for i in range(n):
                res[i] += eff.get(f[i], 0.0)
            groups = {}
            for i in range(n):
                groups.setdefault(f[i], []).append(res[i])
            eff = {g: sum(v) / (len(v) + k) for g, v in groups.items()}
            effects[fi] = eff
            for i in range(n):
                res[i] -= eff[f[i]]
    med = median(res)
    mad = median([abs(r - med) for r in res]) * 1.4826 or 1e-12
    scores = [(abs(res[i] - med) / mad, idx[i], res[i]) for i in range(n)]
    scores.sort(key=lambda t: -t[0])
    return scores


def main():
    path = sys.argv[1]
    scores = analyse(path)
    print("Rows whose bill fits their settings worst (additive robust model residuals):")
    for s, r, e in scores[:10]:
        print(f"row {r}: score {s:.2f}, bill minus expected {e:+.4f}")
    top = [r for _, r, _ in scores[:5]]
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
