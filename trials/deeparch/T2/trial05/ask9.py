import sys
import json
from ask1 import load, to_num
from ask7 import features, predict

GOAL = "Aws-theano-"


def find_strange(path, top=5, k=5):
    header, rows = load(path)
    gi = header.index(GOAL)
    feats = features(header, rows, gi)
    labelled = {}
    for i, r in enumerate(rows):
        v = to_num(r[gi]) if gi < len(r) else None
        if v is not None:
            labelled[i] = v
    resid = []
    for i in list(labelled):
        g = labelled.pop(i)
        if labelled:
            p = predict(feats[i], labelled, feats, k=k)
            resid.append((abs(g - p), i, g, p))
        labelled[i] = g
    if not resid:
        return []
    rs = sorted(r for r, _, _, _ in resid)
    scale = rs[len(rs) // 2] or 1e-9
    resid.sort(key=lambda t: -t[0])
    print("Rows whose bill disagrees most with similar runs (leave-one-out):")
    out = []
    for r, i, g, p in resid[:top]:
        print(" row %d: bill %.4f, expected %.4f, off by %.1fx typical error"
              % (i, g, p, r / scale))
        out.append(i)
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    strange = find_strange(sys.argv[1])
    print("RESULT " + json.dumps({"strange": strange}))


if __name__ == "__main__":
    main()
