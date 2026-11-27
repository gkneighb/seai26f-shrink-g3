import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def num(s):
    try:
        v = float(s)
        if v != v:
            return 0.0
        return v
    except Exception:
        return 0.0


def setup(header):
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if h[:1].isupper() and i not in goals and not h.endswith("X")]
    return goals, feats


def row_score(row, header, goals):
    s = 0.0
    for i in goals:
        if i < len(row):
            v = num(row[i])
            s += v if header[i].endswith("+") else -v
    return s


def row_vec(row, feats):
    out = []
    for i in feats:
        v = num(row[i]) if i < len(row) else 0.0
        out.append(math.log1p(max(v, 0.0)))
    return out


def run(path):
    header, rows = load(path)
    goals, feats = setup(header)
    nf = len(feats)
    maxv = [1e-9] * nf
    hist_vecs, hist_scores = [], []
    preds = []
    flagged = []
    warm, k, window = 12, 7, 2000
    for idx, row in enumerate(rows):
        vec = row_vec(row, feats)
        flag = False
        if len(hist_vecs) >= warm:
            w = [1.0 / m for m in maxv]
            start = max(0, len(hist_vecs) - window)
            dists = []
            for j in range(start, len(hist_vecs)):
                hv = hist_vecs[j]
                d = 0.0
                for a in range(nf):
                    t = (vec[a] - hv[a]) * w[a]
                    d += t * t
                dists.append((d, hist_scores[j]))
            dists.sort(key=lambda x: x[0])
            nn = dists[:k]
            tw = 0.0
            ts = 0.0
            for d, s in nn:
                wt = 1.0 / (math.sqrt(d) + 0.05)
                tw += wt
                ts += wt * s
            pred = ts / tw if tw else 0.0
            if len(preds) >= 8:
                sp = sorted(preds)
                thr = sp[int(0.75 * (len(sp) - 1))]
                if pred >= thr and pred > 0:
                    flag = True
            preds.append(pred)
        if flag:
            flagged.append(idx)
        # goals revealed after decision
        hist_vecs.append(vec)
        hist_scores.append(row_score(row, header, goals))
        for a in range(nf):
            if vec[a] > maxv[a]:
                maxv[a] = vec[a]
    return rows, flagged, header, goals


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    rows, flagged, header, goals = run(sys.argv[1])
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    print("Rows seen: %d, flagged as likely worst offenders: %d" % (len(rows), len(flagged)))
    print("Flagged rows (arrival order): " + ", ".join(map(str, flagged)))
    for r in extra:
        if 0 <= r < len(rows):
            print("Row %d flagged: %s" % (r, r in set(flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
