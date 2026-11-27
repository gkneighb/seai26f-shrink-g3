import sys
import json

from ask1 import load, score_rows, goal_columns, to_num
from ask2 import feature_columns, is_numeric, cell


def candidates(header, data, i, rows):
    """Yield (description, predicate, json) for one column."""
    out = []
    if is_numeric(header[i]):
        vals = sorted({to_num(cell(data[r], i)) for r in rows} - {None})
        if not vals:
            return out
        if len(vals) > 10:
            allv = sorted(to_num(cell(data[r], i)) for r in rows
                          if to_num(cell(data[r], i)) is not None)
            n = len(allv)
            cuts = sorted({allv[min(n - 1, n * q // 8)] for q in range(9)} | {allv[-1]})
            vals = cuts
        for a in range(len(vals)):
            for b in range(a, len(vals)):
                lo, hi = vals[a], vals[b]
                if a == 0 and b == len(vals) - 1:
                    continue
                out.append(({"column": header[i], "lo": lo, "hi": hi}, lo, hi))
    else:
        for v in sorted({cell(data[r], i) for r in rows} - {"?", ""}):
            out.append(({"column": header[i], "value": v}, v, None))
    return out


def matches(row, i, cand, numeric):
    x = cell(row, i)
    if numeric:
        f = to_num(x)
        return f is not None and cand[1] <= f <= cand[2]
    return x == cand[1]


def analyse(path):
    header, data = load(path)
    gcols = goal_columns(header)
    rows = [r for r in range(len(data))
            if any(to_num(cell(data[r], g)) is not None for g in gcols)]
    if not rows:
        return []
    _, scores = score_rows(header, data, rows)
    ordered = sorted(rows, key=lambda r: (-scores[r], r))
    nbad = max(1, len(rows) // 4)
    bad = set(ordered[:nbad])
    rest = [r for r in rows if r not in bad]
    found = []
    for i in feature_columns(header):
        if header[i] == "DATA":
            continue
        numeric = is_numeric(header[i])
        best = None
        for cand in candidates(header, data, i, rows):
            b = sum(1 for r in bad if matches(data[r], i, cand, numeric)) / len(bad)
            o = sum(1 for r in rest if matches(data[r], i, cand, numeric)) / max(1, len(rest))
            if b <= o or b == 0:
                continue
            s = b * b / (b + o)
            if best is None or s > best[0]:
                best = (s, cand[0], b, o)
        if best:
            found.append(best)
    found.sort(key=lambda t: -t[0])
    return found[:6], len(rows), nbad


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    res = analyse(sys.argv[1])
    if not res:
        print("No data.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    found, n, nbad = res
    print(f"Worst quarter of {n} plans ({nbad} plans) by distance from ideal on all four goals.")
    print("Settings most over-represented among the bad plans (share of bad vs share of the rest):")
    for s, f, b, o in found:
        if "value" in f:
            d = f"{f['column']} = {f['value']}"
        else:
            d = f"{f['column']} in [{f['lo']}, {f['hi']}]"
        print(f"  {d}: {b:.0%} of bad vs {o:.0%} of others")
    print("RESULT " + json.dumps({"factors": [f for _, f, _, _ in found]}))


if __name__ == "__main__":
    main()
