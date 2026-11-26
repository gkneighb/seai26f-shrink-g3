import sys
import json
import math

from ask1 import load
from ask2 import num


def strange(header, rows, k=5):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    n = len(rows)
    cols = []
    for i in feats:
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        nums = sorted(v for v in vals if v is not None)
        if not nums:
            continue
        med = nums[len(nums) // 2]
        devs = sorted(abs(v - med) for v in nums)
        mad = devs[len(devs) // 2]
        if mad == 0:
            mean = sum(nums) / len(nums)
            sd = math.sqrt(sum((v - mean) ** 2 for v in nums) / len(nums))
            scale = sd if sd > 0 else 0
            center = mean
        else:
            scale = mad * 1.4826
            center = med
        if scale == 0:
            continue
        cols.append((vals, center, scale))
    scores = []
    for k_ in range(n):
        s = 0.0
        for vals, c, sc in cols:
            v = vals[k_]
            if v is None:
                continue
            z = abs(v - c) / sc
            s += math.log1p(z) ** 2
        scores.append(math.sqrt(s))
    order = sorted(range(n), key=lambda k_: (-scores[k_], k_))
    return order[:k], scores


def main():
    header, rows = load(sys.argv[1])
    top, scores = strange(header, rows)
    print("Methods that look least like the rest of the codebase "
          "(robust outlier score over all metrics; possibly generated code "
          "or unusual hand-written code):")
    for k in top:
        print(f"row {k}: strangeness={scores[k]:.3f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
