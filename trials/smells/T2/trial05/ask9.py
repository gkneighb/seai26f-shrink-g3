import sys
import json
from ask1 import load
from ask2 import val, is_missing


def strangeness(header, rows):
    goals = {i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    n = len(rows)
    X = [[val(r[i]) if i < len(r) and not is_missing(r[i]) else 0.0 for i in feats]
         for r in rows]
    Z = [[0.0] * len(feats) for _ in range(n)]
    for j in range(len(feats)):
        col = sorted(X[k][j] for k in range(n))
        med = col[n // 2]
        devs = sorted(abs(v - med) for v in col)
        mad = devs[n // 2]
        if mad == 0:
            mean = sum(col) / n
            mad = (sum(abs(v - mean) for v in col) / n) or 1.0
        for k in range(n):
            Z[k][j] = (X[k][j] - med) / mad
    scores = []
    for k in range(n):
        # robust: mean of capped squared z-scores
        s = sum(min(z * z, 400.0) for z in Z[k]) / max(1, len(feats))
        scores.append((s, k))
    return scores, feats, Z


def main():
    header, rows = load(sys.argv[1])
    if not rows:
        print("RESULT " + json.dumps({"strange": []}))
        return
    scores, feats, Z = strangeness(header, rows)
    scores.sort(key=lambda t: (-t[0], t[1]))
    top = scores[:5]
    print("Methods that look least like the rest of the codebase "
          "(robust distance from the median across all metrics; "
          "goal labels not used):")
    for s, k in top:
        dev = sorted(((abs(Z[k][j]), header[feats[j]]) for j in range(len(feats))),
                     reverse=True)[:3]
        why = ", ".join(name for _, name in dev)
        print(f"row {k}: strangeness={s:.2f}; most unusual metrics: {why}")
    print("Very large, flat or oddly uniform metric profiles can hint at generated code, "
          "but this is only a statistical hint; review these methods manually.")
    print("RESULT " + json.dumps({"strange": [k for _, k in top]}))


if __name__ == "__main__":
    main()
