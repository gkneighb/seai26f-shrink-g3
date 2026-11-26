import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        else:
            feats.append(i)
    return feats, goals


def num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def run(path):
    header, rows = load(path)
    feats, goals = roles(header)
    isnum = {i: header[i][0].isupper() for i in feats}
    sign = {i: (-1.0 if header[i].endswith("+") else 1.0) for i in goals}

    def fval(row, i):
        v = row[i].strip() if i < len(row) else "?"
        if v == "?" or v == "":
            return None
        if isnum[i]:
            return num(v)
        return v

    X = [[fval(r, i) for i in feats] for r in rows]
    G = [[(num(r[i]) if i < len(r) else None) for i in goals] for r in rows]
    fi = {i: k for k, i in enumerate(feats)}

    hist = []  # indices of rows with known goals
    flagged = []
    K = 5
    WARM = 12
    for n in range(len(rows)):
        if len(hist) >= WARM:
            # goal normalisation
            gl = len(goals)
            lo = [min((G[h][j] for h in hist if G[h][j] is not None), default=0) for j in range(gl)]
            hi = [max((G[h][j] for h in hist if G[h][j] is not None), default=1) for j in range(gl)]
            scores = {}
            for h in hist:
                s = 0.0
                c = 0
                for j in range(gl):
                    v = G[h][j]
                    if v is None:
                        continue
                    d = (hi[j] - lo[j]) or 1.0
                    nv = (v - lo[j]) / d
                    if sign[goals[j]] < 0:
                        nv = 1 - nv
                    s += nv
                    c += 1
                scores[h] = s / c if c else 0.5
            # feature ranges
            flo, fhi = {}, {}
            for k, i in enumerate(feats):
                if isnum[i]:
                    vals = [X[h][k] for h in hist if X[h][k] is not None]
                    vals += [X[n][k]] if X[n][k] is not None else []
                    if vals:
                        flo[k], fhi[k] = min(vals), max(vals)
                    else:
                        flo[k], fhi[k] = 0, 1
            q = X[n]
            dists = []
            for h in hist:
                x = X[h]
                d = 0.0
                for k, i in enumerate(feats):
                    a, b = q[k], x[k]
                    if a is None or b is None:
                        d += 0.25
                    elif isnum[i]:
                        r_ = (fhi[k] - flo[k]) or 1.0
                        t = (a - b) / r_
                        d += t * t
                    else:
                        d += 0.0 if a == b else 1.0
                dists.append((d, h))
            dists.sort()
            nb = dists[:K]
            wsum = 0.0
            psum = 0.0
            for d, h in nb:
                w = 1.0 / (d + 1e-6)
                wsum += w
                psum += w * scores[h]
            pred = psum / wsum
            ss = sorted(scores.values(), reverse=True)  # higher = better
            thr = ss[max(0, int(len(ss) * 0.3) - 1)]
            if pred >= thr:
                flagged.append(n)
        if all(g is not None for g in G[n]) or any(g is not None for g in G[n]):
            hist.append(n)

    print("Rows examined: %d; flagged as likely top-quarter plans: %d" % (len(rows), len(flagged)))
    print("Flagged rows (judged on arrival, before goals were known): %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        print('RESULT {"flagged": []}')
    else:
        run(sys.argv[1])
