import sys
import json
import numpy as np

from ask1 import load
from ask4 import heuristic


def main():
    header, rows = load(sys.argv[1])
    H = heuristic(header, rows)
    order = sorted(range(len(rows)), key=lambda n: (-H[n], n))
    picks = order[:12]
    print("Twelve methods to deep-review (ranked by size, complexity, foreign-data access and coupling;"
          " no goal values were inspected):")
    for n in picks:
        print(f"row {n}: complexity score={H[n]:.2f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": [int(n) for n in picks]}))


if __name__ == "__main__":
    main()
