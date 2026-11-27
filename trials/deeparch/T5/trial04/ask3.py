import sys, json
from ezr import csv, same, cohen, cliffs, ks, adds


def load(path, only=None):
  rows = list(csv(path))
  head, body = rows[0], rows[1:]
  if only is not None:
    body = [body[i] for i in only if 0 <= i < len(body)]
  return head, body


def groups(head, body, col, pick_a):
  at = head.index(col)
  gy = head.index("Aws-theano-")
  a, b = [], []
  for r in body:
    y = r[gy]
    if y == "?" or r[at] == "?" or not isinstance(y, (int, float)):
      continue
    (a if pick_a(r[at]) else b).append(float(y))
  return sorted(a), sorted(b)


def compare(name, a, b):
  if len(a) < 2 or len(b) < 2:
    print("%s: not enough data (%d vs %d)" % (name, len(a), len(b)))
    return "SAME"
  s = same(a, b)
  med = lambda t: t[len(t) // 2]
  print("%s: n=%d vs %d, median %.4g vs %.4g, mean %.4g vs %.4g" % (
    name, len(a), len(b), med(a), med(b), adds(a).mu, adds(b).mu))
  print("  cohen=%.3f cliffs=%.3f ks=%.3f -> %s" % (
    cohen(a, b), cliffs(a, b), ks(a, b), "SAME" if s else "DIFFERENT"))
  return "SAME" if s else "DIFFERENT"


def main(argv):
  only = [int(x) for x in argv[2:]] if len(argv) > 2 else None
  head, body = load(argv[1], only)
  a, b = groups(head, body, "batch_size", lambda v: v == 1)
  named = compare("batch_size==1 vs others (training bill)", a, b)
  coin = "SAME"
  if "coin" in head:
    a, b = groups(head, body, "coin", lambda v: v == "heads")
    coin = compare("coin heads vs tails (check)", a, b)
  if named == "DIFFERENT":
    print("The data agrees: batch size 1 rows have a different bill.")
  else:
    print("The data does not show batch size 1 changing the bill.")
  print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
  main(sys.argv)
