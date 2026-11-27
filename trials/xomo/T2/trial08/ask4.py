import sys
import json

from ask1 import load, score_rows
from ask2 import feature_indices, build_ranges, distance


def run(path, k=5, warmup=8):
    header, data = load(path)
    feats = feature_indices(header)
    flagged = []
    for i in range(len(data)):
        prev = list(range(i))
        if len(prev) < warmup:
            continue
        scored, _ = score_rows(header, data, prev)
        if len(scored) < warmup:
            continue
        ds = [d for d, _ in scored]
        thr = ds[max(0, len(ds) // 4 - 1)]
        ranges = build_ranges(header, data[: i + 1], feats)
        near = sorted(
            (distance(header, data[i], data[r], feats, ranges), dd)
            for dd, r in scored
        )[:k]
        ws = [1.0 / (d + 1e-6) for d, _ in near]
        pred = sum(w * dd for w, (_, dd) in zip(ws, near)) / sum(ws)
        if pred <= thr:
            flagged.append(i)
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("Rows flagged on arrival as likely among the best quarter: " + (", ".join(map(str, flagged)) if flagged else "none"))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
