import sys
import json
import math

from ask1 import load, goal_indexes, to_num, score_rows
from ask2 import feature_indexes


def candidates(header, data, feats, bad):
    base = len(bad) / max(1, len(bad | set()) or 1)
    return base


def analyse(header, data):
    goals = goal_indexes(header)
    scored = score_rows(header, data, list(range(len(data))))
    if len(scored) < 8:
        return []
    scored.sort(reverse=True)
    nbad = max(1, len(scored) // 4)
    bad = set(n for _, n in scored[:nbad])
    ids = [n for _, n in scored]
    base = nbad / len(ids)
    minsup = max(3, int(0.05 * len(ids)))
    feats = feature_indexes(header, set(goals))
    found = []
    for i in feats:
        h = header[i]
        if h[:1].isupper():
            pts = []
            for n in ids:
                x = to_num(data[n][i]) if i < len(data[n]) else None
                if x is not None:
                    pts.append((x, n))
            if not pts:
                continue
            dv = sorted(set(x for x, _ in pts))
            if len(dv) > 12:
                cut = sorted(set(dv[int(q * (len(dv) - 1) / 10)] for q in range(11)))
            else:
                cut = dv
            for a in range(len(cut)):
                for b in range(a, len(cut)):
                    lo, hi = cut[a], cut[b]
                    if lo == cut[0] and hi == cut[-1]:
                        continue
                    m = [n for x, n in pts if lo <= x <= hi]
                    if len(m) < minsup:
                        continue
                    nb = sum(1 for n in m if n in bad)
                    p = nb / len(m)
                    if p <= base:
                        continue
                    found.append(((p - base) * math.sqrt(len(m)), h,
                                  {"column": h, "lo": lo, "hi": hi}, p, len(m)))
        else:
            groups = {}
            for n in ids:
                s = data[n][i].strip() if i < len(data[n]) else "?"
                if s in ("?", ""):
                    continue
                groups.setdefault(s, []).append(n)
            for v, m in groups.items():
                if len(m) < minsup or len(groups) < 2:
                    continue
                nb = sum(1 for n in m if n in bad)
                p = nb / len(m)
                if p <= base:
                    continue
                found.append(((p - base) * math.sqrt(len(m)), h,
                              {"column": h, "value": v}, p, len(m)))
    found.sort(key=lambda t: -t[0])
    out = []
    used = set()
    for sc, h, f, p, n in found:
        if h in used:
            continue
        used.add(h)
        out.append((f, p, n))
        if len(out) >= 6:
            break
    return out, base, nbad, len(ids)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    res = analyse(header, data)
    if not res:
        print("Not enough complete plans to analyse.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    out, base, nbad, total = res
    print(f"Bad plans = worst quarter ({nbad} of {total}) by normalised distance "
          f"from ideal on effort, months, defects and risk. Base rate {base:.0%}.")
    print("Settings most over-represented among bad plans:")
    for f, p, n in out:
        if "value" in f:
            d = f"{f['column']} = {f['value']}"
        else:
            d = f"{f['column']} in [{f['lo']}, {f['hi']}]"
        print(f"  {d}: {p:.0%} of the {n} plans with this are bad")
    print("RESULT " + json.dumps({"factors": [f for f, _, _ in out]}))


if __name__ == "__main__":
    main()
