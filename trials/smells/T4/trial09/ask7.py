import sys
import json

from ask1 import load, score_rows


def pick(header, rows, k=12):
    # Drop goal columns so the goals are never looked at; the heuristic score
    # from ask1 then uses only the metrics.
    keep = [i for i, h in enumerate(header) if not h.endswith("+")]
    h2 = [header[i] for i in keep]
    r2 = [[r[i] if i < len(r) else "?" for i in keep] for r in rows]
    scores, _, _, _ = score_rows(h2, r2)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    return order[:k], scores


def main():
    header, rows = load(sys.argv[1])
    picks, scores = pick(header, rows)
    print("Twelve methods to deep-review (best first), ranked by a size/complexity/coupling")
    print("heuristic without looking at any smell labels:")
    for i in picks:
        print(f"row {i}: score={scores[i]:.3f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
