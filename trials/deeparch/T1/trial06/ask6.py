import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    return header, data


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def group_means(data, ci, gi):
    sums = {}
    for r in data:
        if ci >= len(r) or gi >= len(r):
            continue
        v = r[ci].strip()
        g = to_num(r[gi].strip())
        if v == "?" or g is None:
            continue
        s = sums.setdefault(v, [0.0, 0])
        s[0] += g
        s[1] += 1
    return {k: (s[0] / s[1], s[1]) for k, s in sums.items()}


def main():
    path = sys.argv[1]
    ra, rb = int(sys.argv[2]), int(sys.argv[3])
    header, data = load(path)
    goal = None
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal = i
            break
    ignored = {i for i, h in enumerate(header) if h.endswith("X")}
    gname = header[goal]
    A, B = data[ra], data[rb]
    ga, gb = to_num(A[goal].strip()), to_num(B[goal].strip())
    minimise = gname.endswith("-")

    if ga is None and gb is None:
        better = "a"
    elif ga is None:
        better = "b"
    elif gb is None:
        better = "a"
    elif ga == gb:
        better = "a"
    else:
        better = "a" if ((ga < gb) == minimise) else "b"

    bi, wi = (A, B) if better == "a" else (B, A)

    cands = []
    for i, h in enumerate(header):
        if i == goal or i in ignored:
            continue
        va, vb = A[i].strip(), B[i].strip()
        if va == vb or va == "?" or vb == "?":
            continue
        gm = group_means(data, i, goal)
        vbest, vworst = bi[i].strip(), wi[i].strip()
        if vbest in gm and vworst in gm:
            diff = gm[vworst][0] - gm[vbest][0]
            if not minimise:
                diff = -diff
        else:
            diff = float("-inf")
        cands.append((diff, i))
    cands.sort(key=lambda t: -t[0])
    supporting = [c for c in cands if c[0] > 0 and c[0] != float("-inf")]
    chosen = supporting[:3] if supporting else cands[:3]

    reasons = [{"column": gname, "a": A[goal], "b": B[goal]}]
    for _, i in chosen:
        reasons.append({"column": header[i], "a": A[i], "b": B[i]})

    print(f"Comparing row {ra} (a) with row {rb} (b) on {gname} "
          f"({'lower' if minimise else 'higher'} is better).")
    print(f"Row a bill: {A[goal]}; row b bill: {B[goal]}.")
    print(f"Launch row {better}: it has the lower bill." if minimise
          else f"Launch row {better}.")
    print("Settings that differ, and what the rest of the data says about them "
          "(average bill for rows sharing that value):")
    for _, i in chosen:
        gm = group_means(data, i, goal)
        va, vb = A[i].strip(), B[i].strip()
        def d(v):
            if v in gm:
                return f"{v} -> mean {gm[v][0]:.4g} over {gm[v][1]} rows"
            return f"{v} -> no data"
        print(f"  {header[i]}: a = {d(va)}; b = {d(vb)}")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
