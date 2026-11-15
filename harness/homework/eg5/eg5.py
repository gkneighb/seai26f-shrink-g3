#!/usr/bin/env python3 -B
"""
eg5.py: active learning. A port of ezr-eg5.lua.

USAGE: python3 eg5.py [--key=val ...] [test ...]

OPTIONS: (defaults below are parsed into `the`):
  --file   data file             = data/auto93.csv
  --seed   random seed           = 1234567891
  --round  decimals shown        = 2
  --p      minkowski coefficient = 2
  --few    sample size for cheap guesses = 128
  --stop   min rows before a split halts = 32
  --leaf   tree: min rows in one leaf = 3
  --maxd   tree: max depth       = 4
  --budget acquire: max labels   = 50
  --check  holdout: test rows labelled = 5
  --keepf  acquire: pool kept per cull = 0.66
  --more   acquire: labels per round = 4
  -h       print this help
"""
import os, sys; sys.dont_write_bytecode = True
from math import floor
from types import SimpleNamespace as o

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("eg0", "eg1", "eg2", "eg3", "eg4"):
  sys.path.insert(0, os.path.join(HERE, "..", d))
from rand import rand, srand
import eg1, eg2, eg3, eg4
from eg1 import say, thing
from eg2 import cells
from eg3 import shuffle
from eg4 import Tree

def settings(doc):
  import re
  pat = r"--(\w+)\s+[^=\n]*=\s*(\S+)"
  return o(**{k: thing(v) for k, v in re.findall(pat, doc)})

#------------------------------------------------------- labels
class Tbl(eg4.Tbl):
  """Week 4's table, plus a price on every goal.

  Until now every y cell arrived with the csv. Here a row may be
  born with "?" goals, and `model` is the oracle that fills them
  in -- one purchase per row, made inside disty.
  """

  # lua: function TBL.clone(i,rows,    u)
  #        u = adds(rows, Tbl{i.cols.names})
  #        u.model = i.model
  #        return u end
  def clone(i, rows=None):
    "Same header, fresh summaries, same class, same oracle."
    # eg3's clone builds an eg3.Tbl, which has no acquirer. Lua's
    # Tbl{} carries every TBL method, so build whatever i is.
    u = type(i)([i.cols.names])
    u.model = i.model
    for row in (rows or []): u.add(row)
    return u

  # lua: function TBL.label(i,row,    f)
  #        f = i.model(map(i.cols.x,
  #              function(c) return row[c.at] end), #i.cols.y)
  #        for j, y in ipairs(i.cols.y) do
  #          row[y.at] = y:add(f[j]) end
  #        return row end
  def label(i, row):
    """Buy this row's goals. The model sees x cells only; the
    answers fold into the y summaries, so the ruler that disty
    measures with sharpens as the spending grows."""
    f = i.model([row[c.at] for c in i.cols.x], len(i.cols.y))
    for j, y in enumerate(i.cols.y):
      row[y.at] = y.add(f[j])
    return row

  #----------------------------------------------------- acquire
  # lua: function TBL.acquire(i,rows,cap,lab,lo,hi,
  #                           seen,more,new)
  #        seen = {}
  #        for _,r in ipairs(lab) do seen[r] = true end
  #        while #rows >= 2*the.leaf do
  #          more, new = min(the.more, cap - #lab), {}
  #          for _,r in ipairs(rows) do
  #            if seen[r] then push(new, r)
  #            elseif more > 0 then
  #              more, seen[r] = more - 1, true
  #              push(new, push(lab, r)) end end
  #          if #lab >= cap then return lab end
  #          rows = slice(keysort(rows, (i:poles(new, lo, hi))),
  #                     1, max(1, floor(the.keepf * #rows))) end
  #        return lab end
  def acquire(i, rows, cap, lab, lo=None, hi=None):
    """One sweep: label up to the.more new rows per round, then
    keep the the.keepf of the pool nearest the good pole.

    `seen` is keyed by identity, as Lua keys a table by reference:
    two cars with equal cells are still two purchases.
    """
    seen = {id(r) for r in lab}
    while len(rows) >= 2 * the.leaf:
      more, new = min(the.more, cap - len(lab)), []
      for r in rows:
        if id(r) in seen: new.append(r)
        elif more > 0:
          more -= 1
          seen.add(id(r))
          lab.append(r)
          new.append(r)
      if len(lab) >= cap: return lab           # budget spent
      project = i.poles(new, lo, hi)[0]   # lua's (...) keeps one
      rows = sorted(rows, key=project)[
               :max(1, floor(the.keepf * len(rows)))]
    return lab

  # lua: function TBL.acquirer(i,cap,    lab,lo,hi,t,b4)
  #        lab = {}
  #        while true do
  #          b4  = #lab
  #          lab = i:acquire(shuffle(i.rows), cap, lab, lo, hi)
  #          if #lab >= cap or #lab >= #i.rows or
  #             #lab == b4 then break end
  #          t = keysort(lab, i:Y())
  #          lo, hi = t[1], t[#t] end
  #        return keysort(lab, i:Y()) end
  def acquirer(i, cap):
    """Sweep until the budget is spent, every row is labelled,
    or a sweep buys nothing. Each restart is anchored at the best
    and worst labels so far, so it inherits all that was paid."""
    lab, lo, hi = [], None, None
    while True:
      b4 = len(lab)
      lab = i.acquire(shuffle(i.rows), cap, lab, lo, hi)
      n = len(lab)
      if n >= cap or n >= len(i.rows) or n == b4: break
      t = sorted(lab, key=i.Y())
      lo, hi = t[0], t[-1]
    return sorted(lab, key=i.Y())

  #----------------------------------------------------- holdout
  # lua: function TBL.holdout(i,how,
  #                rows,n,train,test,lab,t,top)
  #        how  = how or function(t2,cap)
  #                 return t2:acquirer(cap) end
  #        rows = shuffle(i.rows)
  #        n    = floor(#rows/2)
  #        train= slice(rows, 1, n)
  #        test = slice(rows, n+1)
  #        lab  = how(i:clone(train), the.budget - the.check)
  #        assert(#lab + the.check <= the.budget)
  #        t    = Tree(i, lab)
  #        top  = slice(keysort(test, function(r)
  #                 return t:leaf(i, r) end), 1, the.check)
  #        return keysort(top, i:Y())[1] end
  def holdout(i, how=None):
    """The honest score. Labels are bought on the train half only;
    a tree grown from them ranks the unseen test half, and the
    last the.check labels confirm the top of that ranking."""
    how = how or (lambda t2, cap: t2.acquirer(cap))
    rows = shuffle(i.rows)
    n = len(rows) // 2
    train, test = rows[:n], rows[n:]
    lab = how(i.clone(train), the.budget - the.check)
    assert len(lab) + the.check <= the.budget    # spend, counted
    t = Tree(i, lab)
    top = sorted(test, key=lambda r: t.leaf(i, r))[:the.check]
    i.checked = sorted(top, key=i.Y())
    return i.checked[0]

#------------------------------------------------ the acquire demo
def test_acquire():
  "spend the budget; how good was the best buy"
  t = Tbl(cells(the.file))
  lab = t.acquirer(the.budget - the.check)
  print("\nacquire list:  best (first)  worst (last)")
  for c in t.cols.all:
    print(f"  {c.name:<12} {lab[0][c.at]!s:<13} {lab[-1][c.at]}")
  print()
  every = sorted(map(t.Y(), t.rows))
  best, mid = t.disty(lab[0]), every[len(every) // 2]
  print(f"{len(lab)} labels of {len(t.rows)} rows: best {best:.3f},"
        f" median row {mid:.3f}, pool best {every[0]:.3f}")
  assert len(lab) <= the.budget - the.check   # budget respected
  assert best < mid                           # and it paid off
  assert t.disty(lab[0]) <= t.disty(lab[-1])  # sorted

#--------------------------------------------- check your port
# 1. "budget respected" fails: 48 labels, cap 45. With 1 label
#    left, the last round still buys 4. A result means "this
#    good for this many labels"; without an honest count, you
#    can't tell a smart search from one that just looked at
#    more rows. See test_overspend.
# 2. Week 3's (.5, 2) is slightly better: 0.082 vs 0.090 mean
#    over 5 seeds. But that's under 2% of the gap from median
#    to best, on only 5 runs -- too small to call real. Not
#    worth the words. See test_strategy.
# 3. x = (a^2 + c^2 - b^2) / 2c sorts rows along the line from
#    lo to hi. Best and second-best are both good and close
#    (c 0.25 vs 0.71), so that line no longer runs from good to
#    bad, and the cull drops rows for the wrong reasons. Small
#    cost here (0.090 vs 0.089): the one restart comes after
#    ~37 of 45 labels. See test_anchor.
# 4. (a) Peek at the test half's true goals: the "winner" hits
#    the pool best, using 244 labels while claiming 50. In a
#    paper: the test winner is the global best and test labels
#    go uncounted. (b) Overspend in training (answer 1): the
#    label count is missing or only given for one stage.
#    See test_cheat.

#------------------------------------------------------- demos
def Pool():
  """A pool whose goals do not exist yet: x cells and two "?"
  goals per row, and an oracle that computes them on demand."""
  u = [["X1", "X2", "X3", "F1-", "F2-"]]
  for _ in range(200):
    u.append([rand(), rand(), rand(), "?", "?"])
  t = Tbl(u)
  def model(xs):                       # two goals, both minimized
    a = (xs[0] - 0.2) ** 2 + (xs[1] - 0.8) ** 2
    b = (xs[0] - 0.9) ** 2 + (xs[2] - 0.5) ** 2
    return [a, b]
  t.model = lambda xs, _ny: model(xs)
  return t

def test_label():
  "goals bought on demand, one row at a time"
  t = Pool()
  y1 = t.cols.y[0]
  r = t.rows[0]
  assert r[y1.at] == "?"               # born blank
  assert y1.n == 0                     # nothing known yet
  t.disty(r)                           # the seam fires
  assert r[y1.at] != "?"               # now labelled
  assert y1.n == 1                     # and folded in
  t.disty(r)                           # ask again: no new label
  print(f"row 1 goals {say(r[3:])}; labels bought so far {y1.n}")
  assert y1.n == 1

def test_holdout():
  "train half buys labels; test half is judged"
  t = Tbl(cells(the.file))
  best = t.holdout()
  worst = t.checked[-1]
  print(f"\n{the.check} checked:     best (returned)  worst")
  for c in t.cols.all:
    print(f"  {c.name:<12} {best[c.at]!s:<16} {worst[c.at]}")
  print()
  every = sorted(map(t.Y(), t.rows))
  mid = every[len(every) // 2]
  print(f"holdout winner {t.disty(best):.3f}, median row {mid:.3f},"
        f" pool best {every[0]:.3f}")
  assert t.disty(best) < mid

def test_holdouts():
  "20 holdouts: report the spread, not one run"
  t = Tbl(cells(the.file))
  every = sorted(map(t.Y(), t.rows))
  mid = every[len(every) // 2]
  ds = sorted(t.disty(t.holdout()) for _ in range(20))
  n = sum(d < mid for d in ds)
  print(f"20 holdouts: lo {ds[0]:.3f}, mid {ds[len(ds) // 2]:.3f},"
        f" hi {ds[-1]:.3f}; beat the median row {n}/20")
  assert ds[len(ds) // 2] < mid        # typical run is useful
  assert n >= 18                       # and it rarely misfires

#------------------------------------------- check-your-port demos
def overspend(i, rows, cap, lab, lo=None, hi=None):
  "acquire with `more = the.more`: no cap on the last round."
  seen = {id(r) for r in lab}
  while len(rows) >= 2 * the.leaf:
    more, new = the.more, []
    for r in rows:
      if id(r) in seen: new.append(r)
      elif more > 0:
        more -= 1; seen.add(id(r)); lab.append(r); new.append(r)
    if len(lab) >= cap: return lab
    rows = sorted(rows, key=i.poles(new, lo, hi)[0])[
             :max(1, floor(the.keepf * len(rows)))]
  return lab

def test_overspend():
  "check 1: uncapped rounds buy past the budget"
  t = Tbl(cells(the.file))
  t.acquire = lambda *a: overspend(t, *a)
  lab = t.acquirer(the.budget - the.check)
  print(f"cap {the.budget - the.check}, bought {len(lab)}")
  assert len(lab) >= the.budget - the.check

def test_strategy():
  "check 2: week 3's (.5, 2) vs the defaults (.66, 4), 5 seeds"
  keep = (the.keepf, the.more)
  for kf, mo in ((0.5, 2), keep):
    the.keepf, the.more = kf, mo
    bs = []
    for s in range(1, 6):
      srand(s)
      t = Tbl(cells(the.file))
      bs.append(t.disty(t.acquirer(the.budget - the.check)[0]))
    print(f"keepf {kf} more {mo}: {' '.join(f'{b:.3f}' for b in bs)}"
          f"  mean {sum(bs) / 5:.3f}")
  the.keepf, the.more = keep

def test_anchor():
  "check 3: restart at best+worst vs best+second, 20 seeds"
  for mode in ("worst", "second"):
    bs, cs = [], []
    for s in range(1, 21):
      srand(s)
      t = Tbl(cells(the.file))
      lab, lo, hi = [], None, None
      while True:
        b4 = len(lab)
        lab = t.acquire(shuffle(t.rows), the.budget - the.check,
                        lab, lo, hi)
        if len(lab) >= the.budget - the.check or len(lab) == b4: break
        u = sorted(lab, key=t.Y())
        lo, hi = u[0], (u[-1] if mode == "worst" else u[1])
        cs.append((len(lab), t.distx(lo, hi)))
      bs.append(min(map(t.Y(), lab)))
    if not cs: print(f"{mode:6}: no restarts"); continue
    print(f"{mode:6}: restarts {len(cs)} after ~{cs[0][0]} labels,"
          f" mean c {sum(c for _, c in cs) / len(cs):.2f},"
          f" mean best {sum(bs) / 20:.3f}")

def test_cheat():
  "check 4: peek at test goals; the score improves, the count lies"
  t = Tbl(cells(the.file))
  rows = shuffle(t.rows)
  train, test = rows[:len(rows) // 2], rows[len(rows) // 2:]
  lab = t.clone(train).acquirer(the.budget - the.check)
  peek = sorted(test, key=t.Y())[0]
  print(f"peeking: winner {t.disty(peek):.3f}, labels claimed"
        f" {len(lab) + the.check}, labels used {len(lab) + len(test)}")

def test_egs():
  "list this week's demos"
  for k, f in sorted(EGS.items()):
    print(f"{k:<10} {f.__doc__ or ''}")

def test_all():
  "all the demos; fail if any of them do"
  bad = 0
  for k, f in sorted(EGS.items()):
    if k in ("all", "egs", "repl"): continue
    srand(the.seed)
    try: f()
    except Exception as e: bad += 1; print(f"FAIL {k}: {e!r}")
  print(f"failures: {bad}")
  assert bad == 0

def sync():
  "Push shared settings into every upstream module; see eg3."
  for mod in (eg1, eg2, eg3, eg4):
    for k, v in vars(the).items():
      if hasattr(mod.the, k): setattr(mod.the, k, v)

def main(funs):
  if "-h" in sys.argv: return print(__doc__)
  for a in sys.argv[1:]:
    if a[:2] == "--" and "=" in a:
      k, v = a[2:].split("=", 1)
      if k in vars(the): setattr(the, k, thing(v))
  sync()
  for a in sys.argv[1:]:
    if (n := "test_" + a) in funs:
      srand(the.seed); funs[n]()

the = settings(__doc__)
EGS = {k[5:]: v for k, v in list(globals().items())
       if k.startswith("test_")}

if __name__ == "__main__": main(globals())
