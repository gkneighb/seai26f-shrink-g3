import csv
import json
import math
import sys


def parse_num(s):
    try:
        return float(s)
    except ValueError:
        return None


def to_json_value(s):
    try:
        return int(s)
    except ValueError:
        pass
    f = parse_num(s)
    return f if f is not None else s


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def analyse(header, rows):
    goal_idx = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal_idx = i
    cost_rows = []
    for row in rows:
        if goal_idx < len(row) and row[goal_idx].strip() != "?":
            v = parse_num(row[goal_idx].strip())
            if v is not None:
                cost_rows.append((row, v))
    n = len(cost_rows)
    if n < 4:
        print("Not enough data")
        return []
    costs = sorted(v for _, v in cost_rows)
    thr = costs[int(0.75 * (n - 1))]
    mean_all = sum(costs) / n
    print(f"{n} runs; mean bill {mean_all:.2f}; expensive = bill >= {thr:.2f} (top quarter)")

    results = []
    for ci, name in enumerate(header):
        if ci == goal_idx or name.endswith("X"):
            continue
        groups = {}
        for row, v in cost_rows:
            val = row[ci].strip() if ci < len(row) else "?"
            if val == "?":
                continue
            groups.setdefault(val, []).append(v)
        best = None
        for val, vs in groups.items():
            k = len(vs)
            if k < 3 or n - k < 3:
                continue
            m_in = sum(vs) / k
            out_sum = sum(costs) - sum(vs)
            m_out = out_sum / (n - k)
            var_in = sum((x - m_in) ** 2 for x in vs) / (k - 1)
            allv = [v for _, v in cost_rows]
            # variance of the rest
            rest_sq = sum(x * x for x in allv) - sum(x * x for x in vs)
            var_out = max((rest_sq - (n - k) * m_out ** 2) / (n - k - 1), 0)
            se = math.sqrt(var_in / k + var_out / (n - k)) or 1e-9
            t = (m_in - m_out) / se
            frac = sum(1 for x in vs if x >= thr) / k
            if best is None or t > best[0]:
                best = (t, val, k, m_in, frac)
        if best and best[0] > 2:
            results.append((best[0], name, best))
    results.sort(reverse=True)
    factors = []
    print("Knob settings that go with expensive runs (strongest first):")
    for t, name, (t_, val, k, m_in, frac) in results[:6]:
        print(f"  {name} = {val}: {k} runs, mean bill {m_in:.2f}, "
              f"{frac*100:.0f}% of them expensive (t={t:.1f})")
        factors.append({"column": name, "value": to_json_value(val)})
    if not factors:
        print("  no single setting stands out")
    return factors


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    factors = analyse(header, rows)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
