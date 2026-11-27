import sys
from ezr import csv, same, adds


def num(v):
  if isinstance(v, bool): return 1.0 if v else 0.0
  if isinstance(v, (int, float)): return float(v)
  return None


def load(path, picks=None):
  rows = list(csv(path))
  head, body = rows[0], rows[1:]
  if picks is not None:
    body = [body[i] for i in picks if 0 <= i < len(body)]
  return head, body


def compare(body, idx, test, goals):
  a = [r for r in body if test(r)]
  b = [r for r in body if not test(r)]
  out, diff = [], False
  for g in goals:
    xs = sorted(x for x in (num(r[g]) for r in a) if x is not None)
    ys = sorted(x for x in (num(r[g]) for r in b) if x is not None)
    if len(xs) < 2 or len(ys) < 2:
      out.append((g, len(xs), len(ys), None, None, None))
      continue
    s = same(xs, ys)
    if not s: diff = True
    out.append((g, len(xs), len(ys), sum(xs)/len(xs), sum(ys)/len(ys), s))
  return diff, out


def report(title, head, out):
  print(title)
  for g, na, nb, ma, mb, s in out:
    if ma is None:
      print("  %s: too few rows (%d vs %d)" % (head[g], na, nb))
    else:
      print("  %s: group A n=%d mean=%.3f | group B n=%d mean=%.3f | %s"
            % (head[g], na, ma, nb, mb, "same" if s else "different"))


def main(argv):
  import json
  picks = [int(x) for x in argv[2:]] if len(argv) > 2 else None
  head, body = load(argv[1], picks)
  loc = head.index("LOC_method")
  goals = [head.index(n) for n in ("Is_LM+", "Is_FE+")]
  def big(r):
    v = num(r[loc])
    return v is not None and v > 50
  d1, o1 = compare(body, loc, big, goals)
  report("LOC_method > 50 (A) vs the rest (B):", head, o1)
  res = {"named": "DIFFERENT" if d1 else "SAME"}
  if "coin" in head:
    c = head.index("coin")
    d2, o2 = compare(body, c, lambda r: r[c] == "heads", goals)
    report("coin heads (A) vs tails (B):", head, o2)
    res["coin"] = "DIFFERENT" if d2 else "SAME"
  else:
    res["coin"] = "SAME"
  if d1:
    print("The data separates long methods (>50 LOC) from the rest on the smell labels.")
  else:
    print("No real difference found between methods over 50 LOC and the rest.")
  print("RESULT " + json.dumps(res))


if __name__ == "__main__":
  main(sys.argv)
