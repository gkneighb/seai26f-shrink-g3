import sys, json
from ezr import csv


def load(path):
  rows = list(csv(path))
  return rows[0], rows[1:]


def strangeness(names, data, k=5):
  xs = [i for i, n in enumerate(names) if not n.endswith("X") and not n.endswith(("+", "-", "!"))]
  yi = [i for i, n in enumerate(names) if n.endswith(("+", "-"))][0]
  lo, hi = {}, {}
  for i in xs:
    v = [r[i] for r in data if isinstance(r[i], (int, float)) and not isinstance(r[i], bool)]
    lo[i], hi[i] = (min(v), max(v)) if v else (0, 1)

  def d(a, b):
    s = 0
    for i in xs:
      p, q = a[i], b[i]
      if isinstance(p, (int, float)) and isinstance(q, (int, float)):
        s += abs(p - q) / ((hi[i] - lo[i]) or 1)
      else:
        s += 0 if p == q else 1
    return s

  ys = [r[yi] for r in data if isinstance(r[yi], (int, float))]
  mu = sum(ys) / len(ys)
  sd = (sum((y - mu) ** 2 for y in ys) / max(1, len(ys) - 1)) ** 0.5 or 1
  scores = []
  for j, r in enumerate(data):
    if not isinstance(r[yi], (int, float)):
      scores.append(0); continue
    near = sorted((d(r, o), m) for m, o in enumerate(data)
                  if m != j and isinstance(o[yi], (int, float)))[:k]
    v = sorted(data[m][yi] for _, m in near)
    med = v[len(v) // 2]
    m_ = sum(v) / len(v)
    s = (sum((t - m_) ** 2 for t in v) / len(v)) ** 0.5
    scores.append(abs(r[yi] - med) / (s + 0.1 * sd))
  return scores


def main():
  names, data = load(sys.argv[1])
  sc = strangeness(names, data)
  order = sorted(range(len(data)), key=lambda j: -sc[j])
  top = order[:5]
  print("Rows whose bill fits their settings worst (kNN residual score):")
  for j in top:
    print("row %d score %.3f bill %s" % (j, sc[j], data[j][-1]))
  for a in sys.argv[2:]:
    try:
      j = int(a)
      print("row %d score %.3f" % (j, sc[j]))
    except (ValueError, IndexError):
      pass
  print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
  main()
