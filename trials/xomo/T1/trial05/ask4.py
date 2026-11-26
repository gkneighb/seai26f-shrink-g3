import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header, rows):
    feats, goals = [], []
    for i, name in enumerate(header):
        if name.endswith("X"):
            continue
        if name[-1] in "+-":
            goals.append((i, 1 if name[-1] == "+" else -1))
            continue
        vals = [r[i] for r in rows if i < len(r) and r[i] != "?"]
        numeric_name = name[0].isupper()
        isnum = False
        if numeric_name:
            try:
                for v in vals:
                    float(v)
                isnum = True
            except ValueError:
                continue  # label-like column, skip
        feats.append((i, isnum))
    return feats, goals


def num(v):
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def scores(hist_goals, ngoals, signs):
    # lower score is better (distance to heaven, normalized)
    lo = [None] * ngoals
    hi = [None] * ngoals
    for g in hist_goals:
        for j, v in enumerate(g):
            if v is None:
                continue
            lo[j] = v if lo[j] is None else min(lo[j], v)
            hi[j] = v if hi[j] is None else max(hi[j], v)
    out = []
    for g in hist_goals:
        s, n = 0.0, 0
        for j, v in enumerate(g):
            if v is None or hi[j] == lo[j]:
                continue
            x = (v - lo[j]) / (hi[j] - lo[j])
            if signs[j] > 0:
                x = 1 - x
            s += x * x
            n += 1
        out.append((s / n) ** 0.5 if n else 1.0)
    return out


def run(path):
    header, rows = load(path)
    feats, goals = roles(header, rows)
    signs = [s for _, s in goals]
    fvals = []
    for r in rows:
        fv = []
        for i, isnum in feats:
            v = r[i] if i < len(r) else "?"
            fv.append(num(v) if isnum else (None if v == "?" else v))
        fvals.append(fv)
    gvals = [[num(r[i]) if i < len(r) else None for i, _ in goals] for r in rows]

    lo = [None] * len(feats)
    hi = [None] * len(feats)
    flagged = []
    seen = []
    warm = 8
    for n in range(len(rows)):
        if len(seen) >= warm:
            sc = scores([gvals[k] for k in seen], len(goals), signs)
            srt = sorted(sc)
            thr = srt[max(0, int(len(srt) * 0.25) - 1)]
            dists = []
            for idx, k in enumerate(seen):
                d, c = 0.0, 0
                for j, (_, isnum) in enumerate(feats):
                    a, b = fvals[n][j], fvals[k][j]
                    if a is None or b is None:
                        continue
                    if isnum:
                        rng = (hi[j] - lo[j]) if lo[j] is not None and hi[j] != lo[j] else 1.0
                        x = abs(a - b) / rng
                    else:
                        x = 0.0 if a == b else 1.0
                    d += x * x
                    c += 1
                d = (d / c) ** 0.5 if c else 1.0
                dists.append((d, sc[idx]))
            dists.sort(key=lambda t: t[0])
            kk = dists[:5]
            wsum = sum(1.0 / (d + 0.05) for d, _ in kk)
            pred = sum(s / (d + 0.05) for d, s in kk) / wsum
            if pred <= thr:
                flagged.append(n)
        seen.append(n)
        for j, (_, isnum) in enumerate(feats):
            v = fvals[n][j]
            if isnum and v is not None:
                lo[j] = v if lo[j] is None else min(lo[j], v)
                hi[j] = v if hi[j] is None else max(hi[j], v)
    return len(rows), flagged


def main():
    path = sys.argv[1]
    total, flagged = run(path)
    print(f"Processed {total} plans in arrival order; flagged {len(flagged)} as likely top-quarter.")
    print("Flagged rows (judged on arrival, before seeing their goals): " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
