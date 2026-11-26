import sys
import json
import ezr


def load(path):
    return list(ezr.csv(path))


def score(t, r):
    s = 0.0
    for c in t.cols.y:
        v = r[c.at]
        if v != "?":
            s += float(v)
    return s


def stream(header, rows, k=7, cap=300, warm=8):
    t = ezr.Tbl([header])
    seen, scores, flagged = [], [], []
    for i, r in enumerate(rows):
        if len(seen) >= warm:
            pool = seen[-cap:]
            sc = scores[-cap:]
            order = sorted(range(len(pool)),
                           key=lambda j: t.distx(r, pool[j]))[:k]
            pred = sum(sc[j] for j in order) / len(order)
            srt = sorted(scores)
            thr = srt[min(len(srt) - 1, int(0.75 * len(srt)))]
            if pred > 0 and pred >= thr and len(flagged) <= 0.3 * (i + 1):
                flagged.append(i)
        t.add(r)
        seen.append(r)
        scores.append(score(t, r))
    return flagged


def main(path, picks=None):
    data = load(path)
    header, rows = data[0], data[1:]
    flagged = stream(header, rows)
    print("Flagged %d of %d arriving methods as likely worst offenders:"
          % (len(flagged), len(rows)))
    print(" ".join(str(i) for i in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
