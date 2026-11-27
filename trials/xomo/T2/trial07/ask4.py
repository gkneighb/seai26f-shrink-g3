import sys
import json
from ask1 import load, score_rows
from ask2 import feature_indices, is_num_col, tofloat


def run(header, rows, k=5, warm=8):
    fi = feature_indices(header)
    flagged = []
    for n in range(len(rows)):
        hist = rows[:n]
        try:
            gi, vals, scores = score_rows(header, hist) if hist else (None, {}, {})
        except ValueError:
            scores = {}
        if len(scores) < warm:
            continue
        ss = sorted(scores.values())
        thr = ss[max(0, len(ss) // 4 - 1)]
        lo, hi = {}, {}
        for i in fi:
            if is_num_col(header[i]):
                v = [tofloat(r[i]) for r in rows[:n + 1] if i < len(r)]
                v = [x for x in v if x is not None]
                if v:
                    lo[i], hi[i] = min(v), max(v)
        cur = rows[n]

        def dist(b):
            tot = 0.0
            for i in fi:
                x = cur[i] if i < len(cur) else "?"
                y = b[i] if i < len(b) else "?"
                if is_num_col(header[i]):
                    fx, fy = tofloat(x), tofloat(y)
                    if fx is None or fy is None:
                        d = 0.5
                    else:
                        span = (hi[i] - lo[i]) or 1.0
                        d = abs(fx - fy) / span
                else:
                    if x == "?" or y == "?":
                        d = 0.5
                    else:
                        d = 0.0 if x == y else 1.0
                tot += d * d
            return tot ** 0.5

        ds = sorted(((dist(hist[m]), m) for m in scores), key=lambda z: (z[0], z[1]))[:k]
        ws = [1.0 / (d + 1e-6) for d, _ in ds]
        pred = sum(w * scores[m] for w, (_, m) in zip(ws, ds)) / sum(ws)
        if pred <= thr:
            flagged.append(n)
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print("Rows flagged on arrival as likely best-quarter plans (judged from features and earlier rows only):")
    print(", ".join(str(n) for n in flagged) if flagged else "none")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
