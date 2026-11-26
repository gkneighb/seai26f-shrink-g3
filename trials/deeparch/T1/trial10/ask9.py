import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(s):
    try:
        return float(s)
    except Exception:
        return None


def bin_column(vals, max_levels=12):
    uniq = sorted(set(v for v in vals if v != "?"))
    if len(uniq) <= max_levels:
        return list(vals)
    nums = [to_float(v) for v in vals]
    ok = sorted(x for x in nums if x is not None)
    if len(ok) < len(vals) / 2:
        return list(vals)
    cuts = [ok[int(len(ok) * k / max_levels)] for k in range(1, max_levels)]
    out = []
    for x in nums:
        if x is None:
            out.append("?")
        else:
            out.append(str(sum(1 for c in cuts if x >= c)))
    return out


def analyze(path):
    header, rows = load(path)
    gi = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            gi = i
    feats = [i for i, h in enumerate(header)
             if i != gi and not h.endswith("X")]
    y = {}
    for n, r in enumerate(rows):
        if gi < len(r):
            v = to_float(r[gi])
            if v is not None:
                y[n] = v
    idx = sorted(y)
    cols = {}
    for c in feats:
        cols[c] = dict(zip(idx, bin_column([rows[n][c] if c < len(rows[n]) else "?" for n in idx])))
    mu = statistics.median(y[n] for n in idx)
    eff = {c: {} for c in feats}
    resid = {n: y[n] - mu for n in idx}

    def pred(n):
        return sum(eff[c].get(cols[c][n], 0.0) for c in feats)

    for _ in range(15):
        for c in feats:
            for n in idx:
                resid[n] += eff[c].get(cols[c][n], 0.0)
            groups = {}
            for n in idx:
                groups.setdefault(cols[c][n], []).append(resid[n])
            eff[c] = {k: statistics.median(v) for k, v in groups.items()}
            for n in idx:
                resid[n] -= eff[c][cols[c][n]]
    res = {n: y[n] - mu - pred(n) for n in idx}
    med = statistics.median(res.values())
    mad = statistics.median(abs(v - med) for v in res.values()) or 1e-12
    score = {n: abs(res[n] - med) / (1.4826 * mad) for n in idx}
    order = sorted(idx, key=lambda n: -score[n])
    return header, rows, y, res, score, order, mu, pred


def main():
    path = sys.argv[1]
    header, rows, y, res, score, order, mu, pred = analyze(path)
    print("Rows whose bill is least consistent with their settings "
          "(robust additive model, residual in robust sigmas):")
    for n in order[:10]:
        print(f"row {n}: bill={y[n]:.4g} expected={mu + pred(n):.4g} "
              f"residual={res[n]:+.4g} score={score[n]:.2f}")
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    for n in extra:
        if n in score:
            print(f"requested row {n}: score={score[n]:.2f}, residual={res[n]:+.4g}")
    print("RESULT " + json.dumps({"strange": order[:5]}))


if __name__ == "__main__":
    main()
