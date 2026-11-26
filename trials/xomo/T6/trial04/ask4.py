import sys, json
from ezr import Tbl, csv, show

K = 5
CAP = 400
MINHIST = 8


def labelled(t, r):
    return all(r[y.at] != "?" for y in t.cols.y)


def run(path):
    src = csv(path)
    header = next(src)
    t = Tbl([header])
    hist = []
    flagged = []
    n = 0
    for i, row in enumerate(src):
        n += 1
        if len(hist) >= MINHIST:
            sample = hist[-CAP:]
            ds = [t.disty(r) for r in sample]
            srt = sorted(ds)
            thr = srt[max(0, len(srt) // 4 - 1)]
            near = sorted((t.distx(row, r), d) for r, d in zip(sample, ds))[:K]
            ws = [1.0 / (d + 1e-6) for d, _ in near]
            pred = sum(w * v for w, (_, v) in zip(ws, near)) / sum(ws)
            if pred <= thr:
                flagged.append(i)
        t.add(row)
        if labelled(t, row):
            hist.append(row)
    return n, flagged


def main(path):
    n, flagged = run(path)
    print("Checked %d arriving plans; %d look like top-quarter plans "
          "(predicted from nearest earlier costed plans)." % (n, len(flagged)))
    print("Flagged rows: " + " ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1])
