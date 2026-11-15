#!/usr/bin/env python3 -B
"""
eg1.py: columns, streaming, forgetting. A port of ezr-eg1.lua.

USAGE: python3 eg1.py [--key=val ...] [test ...]

OPTIONS: (defaults below are parsed into `the`):
  --file   data file             = data/auto93.csv
  --seed   random seed           = 1234567891
  --round  decimals shown        = 2
  -h       print this help
"""
import csv as _csv, os, re, sys; sys.dont_write_bytecode = True
from math import exp, floor, log, sqrt
from types import SimpleNamespace as o

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "eg0"))
from rand import rand, srand           # the Park-Miller stream from eg0

TINY = 1e-32

def say(x):
  "Lua's show: lists print keyless, dicts as sorted `:k v` pairs."
  if isinstance(x, float):
    if x == floor(x): return f"{x:.0f}"
    n = 10 ** the.round               # lua's round: a whole result loses
    v = floor(x * n + 0.5) / n        # its decimal point, and trailing
    return f"{v:.0f}" if v == floor(v) else str(v)   # zeros never appear
  if isinstance(x, (list, tuple)):
    return "{" + " ".join(say(v) for v in x) + "}"
  if isinstance(x, dict): return "{" + " ".join(sorted(
    f":{k} {say(v)}" for k,v in x.items()if str(k)[0]!="_"))+"}"
  return str(x)

def thing(s):
  if (s[1:] if s[:1]=="-" else s).isdigit(): return int(s)
  try: return float(s)
  except ValueError: return s=="True" or (s!="False" and s)

def settings(doc):
  pat = r"--(\w+)\s+[^=\n]*=\s*(\S+)"
  return o(**{k: thing(v) for k,v in re.findall(pat, doc)})

#------------------------------------------------------ the protocol
class Num:
  "A numeric column: n, mu and m2, updated by Welford's method."

  # lua: function Num(name,at)
  #        name = name or ""
  #        return new(NUM, {at=at or 1, name=name, n=0, mu=0, m2=0,
  #                         heaven = name:find"-$" and 0 or 1}) end
  def __init__(i, name="", at=0):
    i.at, i.name = at, name
    i.n, i.mu, i.m2 = 0, 0, 0
    i.heaven = 0 if name.endswith("-") else 1

  def __repr__(i): return say(vars(i))

  # lua: function NUM.add(i,v,inc,    d)
  #        if v == "?" then return v end
  #        inc  = inc or 1
  #        i.n  = i.n + inc
  #        d    = v - i.mu
  #        i.mu = i.mu + inc * d / i.n
  #        i.m2 = i.m2 + inc * d * (v - i.mu); return v end
  def add(i, v, inc=1):
    "Welford, forwards (inc=1) or in reverse (inc=-1)."
    if v == "?": return v
    i.n += inc
    d = v - i.mu
    i.mu += inc * d / i.n
    i.m2 += inc * d * (v - i.mu)
    return v

  # lua: NUM.mid returns i.mu
  def mid(i):
    "Centre: the mean."
    return i.mu

  # lua: function NUM.div(i)
  #        return i.n < 2 and 0 or sqrt(max(i.m2,0) / (i.n-1)) end
  def div(i):
    "Diversity: the standard deviation."
    return 0 if i.n < 2 else sqrt(max(i.m2, 0) / (i.n - 1))

  # lua: function NUM.reset(i) i.n, i.mu, i.m2 = 0, 0, 0 end
  def reset(i):
    "Back to empty."
    i.n, i.mu, i.m2 = 0, 0, 0

  # lua: function NUM.norm(i,v,    z)
  #        if v == "?" then return v end
  #        z = (v - i.mu) / (i:div() + TINY)
  #        return 1 / (1 + exp(-1.702 * max(-3, min(3, z)))) end
  def norm(i, v):
    "v's cdf, via a logistic; 0..1."
    if v == "?": return v
    z = (v - i.mu) / (i.div() + TINY)
    return 1 / (1 + exp(-1.702 * max(-3, min(3, z))))

  # lua: function NUM.dist(i,a,b)
  #        if a == "?" and b == "?" then return 1 end
  #        a, b = i:norm(a), i:norm(b)
  #        if a == "?" then a = b > 0.5 and 0 or 1 end
  #        if b == "?" then b = a > 0.5 and 0 or 1 end
  #        return abs(a - b) end
  def dist(i, a, b):
    "Gap between two numbers; 0..1."
    if a == "?" and b == "?": return 1
    a, b = i.norm(a), i.norm(b)
    if a == "?": a = 0 if b > 0.5 else 1
    if b == "?": b = 0 if a > 0.5 else 1
    return abs(a - b)

  # lua: function NUM.holds(i,x,v) return x == "?" or x <= v end
  def holds(i, x, v):
    "Does cell x fall on the yes side of a cut at v?"
    return x == "?" or x <= v

  # lua: function NUM.__sub(i,j,    n,d)
  #        n = i.n - j.n
  #        if n < 1 then return Num(i.name, i.at) end
  #        d = j.mu - i.mu
  #        return new(NUM, {name=i.name, at=i.at,
  #                  heaven=i.heaven, n=n,
  #                  mu=(i.n*i.mu - j.n*j.mu) / n,
  #                  m2=max(0, i.m2 - j.m2 - d*d*i.n*j.n/n)}) end
  def __sub__(i, j):
    "Whole column minus whole column: what is left of i after j."
    n = i.n - j.n
    if n < 1: return Num(i.name, i.at)
    d = j.mu - i.mu
    out = Num(i.name, i.at)
    out.n = n
    out.mu = (i.n*i.mu - j.n*j.mu) / n
    out.m2 = max(0, i.m2 - j.m2 - d*d*i.n*j.n/n)
    return out

class Sym:
  "A symbolic column: nothing but the counts."

  # lua: function Sym(name,at)
  #        return new(SYM, {at=at or 1, name=name or "",
  #                         n=0, has={}}) end
  def __init__(i, name="", at=0):
    i.at, i.name = at, name
    i.n, i.has = 0, {}

  def __repr__(i): return say(vars(i))

  # lua: function SYM.add(i,v,inc)
  #        if v == "?" then return v end
  #        inc = inc or 1
  #        i.n = i.n + inc
  #        i.has[v] = inc + (i.has[v] or 0)
  #        if i.has[v] <= 0 then i.has[v] = nil end
  #        return v end
  def add(i, v, inc=1):
    "Count a symbol; inc=-1 forgets it."
    if v == "?": return v
    i.n += inc
    i.has[v] = inc + i.has.get(v, 0)
    if i.has[v] <= 0: del i.has[v]
    return v

  # lua: function SYM.mid(i,    hi,out)
  #        hi = -1
  #        for k, n in pairs(i.has) do
  #          if n > hi then hi, out = n, k end end
  #        return out end
  def mid(i):
    "Centre: the mode, the most common symbol."
    hi = -1
    out = None
    for k, n in i.has.items():
      if n > hi: hi, out = n, k
    return out

  # lua: function SYM.div(i)
  #        return sum(i.has, function(n,    p)
  #          p = n / i.n
  #          return -p * log(p) / log(2) end) end
  def div(i):
    "Diversity: entropy of the counts, in bits."
    return sum(-p * log(p) / log(2)
               for p in (n / i.n for n in i.has.values()))

  # lua: function SYM.reset(i) i.n, i.has = 0, {} end
  def reset(i):
    "Back to empty."
    i.n, i.has = 0, {}

  # lua: function SYM.norm(i,v) return v end
  def norm(i, v):
    "Syms have no cdf, so v comes back untouched."
    return v

  # lua: function SYM.dist(i,a,b)
  #        if a == "?" and b == "?" then return 1 end
  #        return a ~= b and 1 or 0 end
  def dist(i, a, b):
    "Gap between two symbols; 0 if equal, else 1."
    if a == "?" and b == "?": return 1
    return 1 if a != b else 0

  # lua: function SYM.holds(i,x,v) return x == "?" or x == v end
  def holds(i, x, v):
    "Does cell x fall on the yes side of a cut at v?"
    return x == "?" or x == v

  # lua: function SYM.__sub(i,j,    out,n)
  #        out = Sym(i.name, i.at)
  #        for k,v in pairs(i.has) do
  #          n = v - (j.has[k] or 0)
  #          if n > 0 then out.has[k] = n; out.n = out.n + n end end
  #        return out end
  def __sub__(i, j):
    "Whole column minus whole column: what is left of i after j."
    out = Sym(i.name, i.at)
    for k, v in i.has.items():
      n = v - j.has.get(k, 0)
      if n > 0:
        out.has[k] = n
        out.n += n
    return out

#--------------------------------------------------- check your port
# 1. Welford converges. Adding 10,20,30 one at a time gives mu
#    10,15,20 and sd 0,7.07,10. The first value fixes mu with no
#    spread yet, so div() returns 0 while n < 2. Each later value
#    drags mu by d/n, a step that shrinks as n grows, and grows m2 by
#    the product of the errors measured before and after that move.
# 2. Entropy of a,a,a is 0 bits: one symbol, p=1, and -1*log2(1) is 0,
#    so no surprise is left to measure. Entropy of a,b,c is log2(3) =
#    1.58 bits: three equally likely symbols, the most diverse a 3-way
#    column can be.
# 3. The assert needs < 1e-9 because Welford's reverse pass is not the
#    algebraic inverse of the forward pass. Floats are binary
#    fractions of fixed width, so every add rounds, and adding then
#    subtracting the same 50 values retraces a slightly different path
#    -- measured here at 3.3e-16, a few units in the last place. "=="
#    asks whether the exact bits match; what we mean is "equal to
#    within rounding", which is a tolerance. Never compare computed
#    floats with ==.
# 4. Done in eg0: ../eg0/rand.lua and ../eg0/rand.py print the same 20
#    numbers, and `rand` is imported from there above rather than
#    copied, so the two can never drift apart.

def adds(src, i=None):
  "Fold a list or an iterator into a summary; a Num by default."
  i = Num() if i is None else i
  for v in src: i.add(v)
  return i

def cells(file):
  "Stream a csv, coercing each cell. Bare paths sit beside this script."
  if not os.path.exists(file):
    file = os.path.join(os.path.dirname(os.path.abspath(__file__)), file)
  with open(file) as f:
    for row in _csv.reader(f):
      yield [thing(s) for s in row]

#-------------------------------------------------------------------- demos
def test_the():
  "the settings, all in one table"
  print(say(vars(the)))
  assert the.seed == 1234567891 and the.round == 2

def test_csv():
  "stream rows from the default csv file"
  n = 0
  for row in cells(the.file):
    n += 1
    if n <= 3: print(say(row))
  print(f"{n} rows")
  assert n == 399

def test_col():
  "Num and Sym summaries"
  n = adds([1, 2, 3, 4, 5])
  s = adds(["a", "a", "b"], Sym())
  print(say(dict(mu=n.mid(), sd=n.div(), mode=s.mid(), ent=s.div())))
  assert n.mid() == 3 and s.mid() == "a"

def test_without():
  "(a+b) minus b == a"
  a, b = adds([1, 2, 3, 4, 5]), adds([10, 20, 30])
  w = adds([10, 20, 30], adds([1, 2, 3, 4, 5])) - b
  print(say(dict(mu=w.mu, sd=w.div())))
  assert abs(w.mu - a.mu) < 1e-9

def test_sub():
  "add, then forget: the stats round-trip"
  c = Num()
  for _ in range(100): c.add(rand())
  n1, mu1 = c.n, c.mu
  xtra = []
  for _ in range(50):
    xtra.append(rand()); c.add(xtra[-1])
  for v in xtra: c.add(v, -1)
  print(say(dict(n=c.n, mu=c.mu, was=mu1)))
  assert c.n == n1 and abs(c.mu - mu1) < 1e-9

def test_welford():
  "check 1: watch mu and sd converge"
  n = Num()
  for v in [10, 20, 30]:
    n.add(v)
    print(say(dict(v=v, mu=n.mid(), sd=n.div())))
  assert n.mid() == 20

def test_entropy():
  "check 2: no surprise, then maximum surprise"
  for src in (["a", "a", "a"], ["a", "b", "c"]):
    print(say(dict(saw="".join(src), ent=adds(src, Sym()).div())))
  assert adds(["a"] * 3, Sym()).div() == 0

def test_egs():
  "list this week's demos"
  for k, f in sorted(EGS.items()):
    print(f"{k:<10} {f.__doc__ or ''}")

def test_all():
  "all the demos; fail if any of them do"
  bad = 0
  for k, f in sorted(EGS.items()):
    if k in ("all", "egs"): continue
    srand(the.seed)
    try: f()
    except Exception as e: bad += 1; print(f"FAIL {k}: {e}")
  print(f"failures: {bad}")
  assert bad == 0

def main(funs):
  if "-h" in sys.argv: return print(__doc__)
  for a in sys.argv[1:]:
    if a[:2]=="--" and "=" in a:
      k,v = a[2:].split("=",1)
      if k in vars(the): setattr(the, k, thing(v))
  for a in sys.argv[1:]:
    if (n := "test_"+a) in funs:
      srand(the.seed); funs[n]()

the = settings(__doc__)
EGS = {k[5:]: v for k, v in list(globals().items()) if k.startswith("test_")}

if __name__=="__main__": main(globals())
