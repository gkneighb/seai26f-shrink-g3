import sys, csv, json, math


def load(path, only=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def fmt(x):
    return int(x) if float(x).is_integer() else x


def main():
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    header, rows = load(path, only or None)
    N = len(rows)
    if N == 0:
        print('RESULT {"factors": []}')
        return
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    feats = [i for i, h in enumerate(header)
             if h[-1] not in "+-" and not h.endswith("X")]

    # badness: mean percentile rank over goals (all treated by direction)
    bad_score = [0.0] * N
    for g in goals:
        sign = 1 if header[g][-1] == "-" else -1
        vals = [num(r[g]) if g < len(r) else None for r in rows]
        idx = [i for i in range(N) if vals[i] is not None]
        idx.sort(key=lambda i: sign * vals[i])
        for rank, i in enumerate(idx):
            bad_score[i] += rank / max(1, len(idx) - 1)
    order = sorted(range(N), key=lambda i: -bad_score[i])
    B = max(1, N // 4)
    bad = set(order[:B])
    print(f"{N} plans analysed; the worst {B} (top quarter on combined "
          f"effort/months/defects/risk badness) are treated as 'bad'.")

    base = B / N
    cands = []
    for c in feats:
        name = header[c]
        col = [r[c] if c < len(r) else "?" for r in rows]
        ok = [i for i in range(N) if col[i] not in ("?", "")]
        if len(ok) < 5:
            continue
        isnum = name[0].isupper()
        nums = {}
        if isnum:
            for i in ok:
                v = num(col[i])
                if v is None:
                    isnum = False
                    break
                nums[i] = v
        best = None
        if isnum:
            u = sorted(set(nums.values()))
            if len(u) < 2:
                continue
            if len(u) > 12:
                s = sorted(nums.values())
                u = sorted(set(s[min(len(s) - 1, k * len(s) // 10)] for k in range(10)) | {s[-1]})
            for a in range(len(u)):
                for b in range(a, len(u)):
                    lo, hi = u[a], u[b]
                    sel = [i for i in nums if lo <= nums[i] <= hi]
                    n = len(sel)
                    if n < 0.05 * N or n == len(nums):
                        continue
                    k = sum(1 for i in sel if i in bad)
                    sc = (k / n - base) * math.sqrt(n)
                    if best is None or sc > best[0]:
                        best = (sc, k / n, {"column": name, "lo": fmt(lo), "hi": fmt(hi)})
        else:
            for v in set(col[i] for i in ok):
                sel = [i for i in ok if col[i] == v]
                n = len(sel)
                if n < 0.05 * N or n == len(ok):
                    continue
                k = sum(1 for i in sel if i in bad)
                sc = (k / n - base) * math.sqrt(n)
                if best is None or sc > best[0]:
                    best = (sc, k / n, {"column": name, "value": v})
        if best and best[0] > 0 and best[1] > base * 1.1:
            cands.append(best)
    cands.sort(key=lambda x: -x[0])
    top = cands[:6]
    print("Bad plans have in common (share of plans with this setting that are bad, "
          f"baseline {base:.0%}):")
    for sc, prec, f in top:
        if "value" in f:
            d = f"{f['column']} = {f['value']}"
        else:
            d = f"{f['column']} in [{f['lo']}, {f['hi']}]"
        print(f"  {d}: {prec:.0%} bad")
    print("RESULT " + json.dumps({"factors": [t[2] for t in top]}))


if __name__ == "__main__":
    main()
