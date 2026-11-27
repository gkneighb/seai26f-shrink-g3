import json
import sys

from ask1 import load, goal_cols, score_rows
from ask2 import feature_cols, build_model, dist


def run(path, k=5, warmup=8):
    header, data = load(path)
    cols = feature_cols(header)
    flagged = []
    seen = []
    for t in range(len(data)):
        if len(seen) >= warmup:
            scored, _ = score_rows(header, data, seen)
            if len(scored) >= warmup:
                sc = {idx: s for s, idx in scored}
                vals = sorted(sc.values())
                thr = vals[max(0, int(len(vals) * 0.25) - 1)]
                info = build_model(header, data, cols, seen)
                ds = sorted((dist(info, data[t], data[i]), i) for i in sc)
                nb = ds[:k]
                ws = [1.0 / (d + 1e-6) for d, _ in nb]
                pred = sum(w * sc[i] for w, (_, i) in zip(ws, nb)) / sum(ws)
                if pred <= thr:
                    flagged.append(t)
        seen.append(t)
    return flagged, len(data)


def main():
    flagged, n = run(sys.argv[1])
    print(f"Processed {n} plans in arrival order.")
    print(f"Flagged {len(flagged)} plans as likely top-quarter on arrival:")
    print(", ".join(str(r) for r in flagged) if flagged else "none")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
