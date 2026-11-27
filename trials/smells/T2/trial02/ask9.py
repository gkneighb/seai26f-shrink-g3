import sys
import json

from ask1 import load
from ask2 import fnum, setup


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def strange(path, k=5, top=5):
    header, rows = load(path)
    goals, feats = setup(header)
    cols = []
    for i in feats:
        vals = [fnum(r[i]) if i < len(r) else None for r in rows]
        present = [v for v in vals if v is not None]
        if not present:
            continue
        med = median(present)
        s = sorted(present)
        iqr = s[int(0.75 * (len(s) - 1))] - s[int(0.25 * (len(s) - 1))]
        if iqr <= 0:
            mad = median([abs(v - med) for v in present])
            iqr = mad * 1.4826
        if iqr <= 0:
            iqr = (s[-1] - s[0]) / 4.0
        if iqr <= 0:
            continue
        cols.append((i, [(med if v is None else v) for v in vals], med, iqr))
    n = len(rows)
    vecs = []
    for r in range(n):
        vecs.append([max(-10.0, min(10.0, (c[1][r] - c[2]) / c[3])) for c in cols])
    scores = []
    if n <= 2500:
        for a in range(n):
            va = vecs[a]
            ds = sorted(sum((x - y) ** 2 for x, y in zip(va, vecs[b]))
                        for b in range(n) if b != a)
            kk = ds[:k]
            scores.append(sum(d ** 0.5 for d in kk) / max(len(kk), 1))
    else:
        for a in range(n):
            scores.append(sum(x * x for x in vecs[a]) ** 0.5)
    order = sorted(range(n), key=lambda a: (-scores[a], a))[:top]
    details = {}
    for a in order:
        dev = sorted(((abs(vecs[a][j]), header[cols[j][0]], rows[a][cols[j][0]])
                      for j in range(len(cols))), key=lambda t: -t[0])[:3]
        details[a] = dev
    return order, scores, details


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    order, scores, details = strange(sys.argv[1])
    print("Methods least like the rest of the codebase (distance to nearest "
          "neighbours on robust-scaled metrics; goal columns not used):")
    for a in order:
        d = ", ".join(f"{name}={val}" for _, name, val in details[a])
        print(f"row {a}: strangeness {scores[a]:.2f}; most unusual: {d}")
    print("Rows with extreme, atypical metric combinations are candidates for "
          "generated or machine-written code; check them by hand.")
    print("RESULT " + json.dumps({"strange": order}))


if __name__ == "__main__":
    main()
