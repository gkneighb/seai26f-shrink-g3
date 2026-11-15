#!/usr/bin/env lua
--[[
ezr-verbose.lua
===============

A long-hand, heavily commented rewrite of ezr.lua.

What is different from ezr.lua:
  * Every public function, method, class and table field keeps the
    SAME name as in ezr.lua (Num, Sym, Tbl, TBL.acquire, node.lo,
    tree.yes, ...). Demo files such as ezr-eg4.lua can therefore use
    this file in place of ezr.lua without any other change.
  * The first argument of every method is called `self` (ezr.lua
    calls it `i`).
  * Local variables get descriptive names and are declared with
    `local` where they are used, instead of being smuggled in as
    extra function parameters after a "wide gap".
  * Dense idioms -- `a and b or c`, chained assignments, one-line
    loops, `map(t, "method")` -- are unrolled into plain loops and
    if/else blocks.
  * Every section and every function explains what it does, why, and
    what shape of data goes in and comes out.

The behaviour (including the order in which random numbers are drawn)
is intended to be identical to ezr.lua, so a given seed should print
the same results.

To use it from a demo file, change   require"ezr"
                               to    require"ezr-verbose"
]]

-------------------------------------------------------------------------------
-- HELP TEXT AND SETTINGS
-------------------------------------------------------------------------------
-- The help string below is not just documentation: ezr-lib.lua parses
-- every `name=value` word that follows whitespace in it and turns them
-- into the global settings table `the`. So `budget=50` below creates
-- `the.budget = 50`. Command-line flags like `--budget=100` can then
-- override these defaults. Because the manual and the defaults are the
-- same text, they can never disagree.
--
-- NOTE: this text must declare exactly the same option names as ezr.lua;
-- ezr-lib's `also` crashes if the same option is declared twice.
local help = [[
ezr3.lua: multi-goal trees, XAI, active learning, optimization.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license.

A holdout score rig, and the stats
that police it. Demos live next door in ezr-eg.lua; the
batteries below, in lib.lua.

usage:
  ezr [-h] [--key=val ..] [--demo ..]

or, adding demos from your own script:
  local ezr = require"ezr-eg"
  ezr.eg["--myDemo"] = function() print(ezr.the.seed) end
  ezr.go(ezr.eg)

inference options:
  budget=50    acquire: max labels
  cap=1024     holdout: max rows kept
  check=5      holdout: test rows labelled
  few=128      sample size for cheap guesses
  keepf=0.66   acquire: pool kept per cull
  leaf=3       tree: min rows in one leaf
  maxd=4       tree: max depth
  more=4       acquire: labels per round
  p=2          minkowski coefficient
  stop=32      min rows before a split halts]]

-------------------------------------------------------------------------------
-- LOCAL SHORTCUTS TO MATH FUNCTIONS
-------------------------------------------------------------------------------
-- Looking up `math.abs` every time is both wordy and (slightly) slower,
-- so we copy the functions we need into locals once.
local abs   = math.abs
local exp   = math.exp
local log   = math.log
local sqrt  = math.sqrt
local max   = math.max
local min   = math.min
local floor = math.floor
local huge  = math.huge

-- A tiny number added to denominators so we never divide by zero.
local TINY = 1e-32

-- Triangle markers used when printing trees. They are built byte by
-- byte from their UTF-8 encodings so this source file stays pure ASCII.
local UP   = string.char(0xE2, 0x96, 0xB2) -- U+25B2, the "best leaf" marker
local DOWN = string.char(0xE2, 0x96, 0xBC) -- U+25BC, the "worst leaf" marker

-------------------------------------------------------------------------------
-- MODULE SET-UP
-------------------------------------------------------------------------------
-- 1. Make `require` look for files in the same folder as this script,
--    no matter which directory the user ran Lua from. arg[0] is the
--    script's path; stripping everything after the last "/" leaves its
--    folder.
local scriptPath   = (arg and arg[0]) or ""
local scriptFolder = scriptPath:gsub("[^/]*$", "")
package.path = scriptFolder .. "?.lua;" .. package.path

-- 2. Create a private environment for this module.
--
--    In Lua, "global" variables are really fields of a table called
--    _ENV. By replacing _ENV with a fresh table, every `function Foo()`
--    below is stored in that table instead of the real globals. The
--    table's metatable says "if a name is not found here, look it up in
--    ezr-lib" -- and ezr-lib in turn falls back to Lua's normal globals
--    (_G). So inside this file we can call lib helpers (map, keysort,
--    new, ...) and standard functions (print, ipairs, ...) by their bare
--    names.
--
--    At the very end of the file we `return _ENV`, which makes that
--    table the module: everything defined here is exported.
local library = require"ezr-lib"
local _ENV = setmetatable({}, {__index = library})

--    Lua 5.1 and LuaJIT do not understand `local _ENV`; they use
--    setfenv instead. On newer Luas setfenv does not exist, so this line
--    does nothing there.
if setfenv then setfenv(1, _ENV) end

-- 3. Add this file's options to the shared settings table `the`.
--    (`the` is created by ezr-lib; `also` merges new options into it
--    in place and returns it.)
the = the:also(help)

-- 4. Declare the class tables. Each is an empty table that will hold
--    the methods of its class. ezr-lib's `new(class, fields)` turns a
--    plain table of fields into an instance of that class.
NUM  = {}  -- summary of a numeric column
SYM  = {}  -- summary of a symbolic column
COLS = {}  -- all the column summaries of a table, sorted by role
TBL  = {}  -- a table: rows plus their column summaries
NODE = {}  -- one node in a cluster tree built by recursive halving
TREE = {}  -- one node in a decision tree built by best cuts

--[[---------------------------------------------------------------------------
READING GUIDE: TYPE NAMES USED IN THE COMMENTS

  col   a NUM or a SYM (both have the same methods)
  row   a Lua list of cells, one cell per column. A cell is a number,
        a string, a boolean, or the string "?" meaning "unknown".
  list  a table used as an array (keys 1, 2, 3, ...)
  dict  a table used as a map (arbitrary keys)
  fun   a function
-----------------------------------------------------------------------------]]

-------------------------------------------------------------------------------
-- COLUMNS
-------------------------------------------------------------------------------
-- Every column of a table is summarised by either a NUM (numbers) or a
-- SYM (symbols). Which one is decided by the first letter of the
-- column's name in the header row:
--
--     lowercase first letter  ->  SYM   (e.g. "origin")
--     uppercase first letter  ->  NUM   (e.g. "Weight")
--
-- Both kinds answer the same five questions, so the rest of the code
-- never needs to know which kind it is holding:
--
--     add(v)      remember one more value (or forget one)
--     mid()       the "middle" value (mean or mode)
--     div()       how spread out the values are (sd or entropy)
--     norm(v)     map a value onto 0..1
--     dist(a,b)   how far apart two values are, on 0..1

-- Col(name, at) -> NUM or SYM
--   name : the column's header text
--   at   : the column's position (1-based) in each row
function Col(name, at)
  local startsWithLowercase = name:find"^%l"
  if startsWithLowercase then
    return Sym(name, at)
  else
    return Num(name, at)
  end
end

-- Num(name?, at?) -> NUM
--   An empty summary of a numeric column.
--
--   Fields:
--     at      column position in a row (default 1)
--     name    header text (default "")
--     n       how many values have been seen
--     mu      running mean
--     m2      running sum of squared differences from the mean
--             (Welford's algorithm; variance = m2 / (n - 1))
--     heaven  the ideal value of this column after normalisation:
--             0 if the name ends in "-" (we want to MINIMISE it),
--             1 otherwise (we want to MAXIMISE it)
function Num(name, at)
  name = name or ""
  local heaven
  if name:find"-$" then
    heaven = 0
  else
    heaven = 1
  end
  return new(NUM, {
    at     = at or 1,
    name   = name,
    n      = 0,
    mu     = 0,
    m2     = 0,
    heaven = heaven,
  })
end

-- Sym(name?, at?) -> SYM
--   An empty summary of a symbolic column.
--
--   Fields:
--     at    column position in a row (default 1)
--     name  header text (default "")
--     n     how many values have been seen
--     has   dict mapping each symbol to how often it was seen
function Sym(name, at)
  return new(SYM, {
    at   = at or 1,
    name = name or "",
    n    = 0,
    has  = {},
  })
end

-- SYM:add(value, increment?) -> value
--   Count one more occurrence of `value`.
--   `increment` defaults to 1. Passing -1 FORGETS one occurrence
--   instead, which is how rows are removed from a table.
--   Unknown values ("?") are ignored.
function SYM.add(self, value, increment)
  if value == "?" then
    return value
  end

  increment = increment or 1
  self.n = self.n + increment

  local oldCount = self.has[value] or 0
  self.has[value] = oldCount + increment

  -- If we have forgotten every occurrence, drop the key entirely so
  -- the symbol no longer shows up when we loop over `has`.
  if self.has[value] <= 0 then
    self.has[value] = nil
  end

  return value
end

-- NUM:add(value, increment?) -> value
--   Update the running mean (mu) and spread (m2) in one pass, using
--   Welford's online algorithm. With increment = -1 the same formula
--   runs backwards and removes the value instead.
--   Unknown values ("?") are ignored.
function NUM.add(self, value, increment)
  if value == "?" then
    return value
  end

  increment = increment or 1
  self.n = self.n + increment

  local differenceFromOldMean = value - self.mu
  self.mu = self.mu + increment * differenceFromOldMean / self.n

  local differenceFromNewMean = value - self.mu
  self.m2 = self.m2 + increment * differenceFromOldMean * differenceFromNewMean

  return value
end

-- SYM:mid() -> symbol
--   The "middle" of a symbolic column is its mode: the most common
--   symbol. (On ties, whichever `pairs` visits first wins.)
function SYM.mid(self)
  local highestCount = -1
  local mostCommon
  for symbol, count in pairs(self.has) do
    if count > highestCount then
      highestCount = count
      mostCommon   = symbol
    end
  end
  return mostCommon
end

-- NUM:mid() -> number
--   The "middle" of a numeric column is its mean.
function NUM.mid(self)
  return self.mu
end

-- SYM:div() -> number
--   Diversity of a symbolic column: the entropy of its counts, in bits.
--       entropy = - sum over symbols of  p * log2(p)
--   0 means every value is the same; bigger means more mixed.
--
--   We compute log2(p) as log(p) / log(2) because the two-argument
--   form math.log(x, base) does not exist in Lua 5.1.
function SYM.div(self)
  local entropy = 0
  for _, count in pairs(self.has) do
    local probability = count / self.n
    entropy = entropy + (-probability * log(probability) / log(2))
  end
  return entropy
end

-- NUM:div() -> number
--   Diversity of a numeric column: its sample standard deviation.
--   Fewer than two values means no spread at all, so we return 0.
--   (max(m2, 0) guards against tiny negative values caused by
--   floating-point error after many adds and subtracts.)
function NUM.div(self)
  if self.n < 2 then
    return 0
  end
  local variance = max(self.m2, 0) / (self.n - 1)
  return sqrt(variance)
end

-- SYM:norm(value) -> value
--   Symbols have no natural 0..1 scale, so they come back unchanged.
function SYM.norm(self, value)
  return value
end

-- NUM:norm(value) -> number in 0..1 (or "?")
--   Where does `value` sit in this column's distribution?
--
--   1. Convert to a z-score: how many standard deviations from the
--      mean. Clamp it to -3..3 so outliers cannot dominate.
--   2. Pass it through a logistic curve. The constant 1.702 makes the
--      logistic a very close approximation of the normal CDF, so the
--      result is roughly "the fraction of values below this one".
function NUM.norm(self, value)
  if value == "?" then
    return value
  end
  local zScore  = (value - self.mu) / (self:div() + TINY)
  local clamped = max(-3, min(3, zScore))
  return 1 / (1 + exp(-1.702 * clamped))
end

-------------------------------------------------------------------------------
-- COLUMN TESTS (used by the decision tree)
-------------------------------------------------------------------------------
-- A decision tree splits rows with tests like "Weight <= 3000" or
-- "origin == 2". `holds` answers: does this cell pass the test?
--
-- An unknown cell ("?") always passes. That way a row with missing data
-- is never dropped: it simply follows the "yes" branch.

-- SYM:holds(cell, symbol) -> boolean
--   Symbols are tested for equality.
function SYM.holds(self, cell, symbol)
  if cell == "?" then
    return true
  end
  return cell == symbol
end

-- NUM:holds(cell, threshold) -> boolean
--   Numbers are tested against a threshold.
function NUM.holds(self, cell, threshold)
  if cell == "?" then
    return true
  end
  return cell <= threshold
end

-------------------------------------------------------------------------------
-- TABLES
-------------------------------------------------------------------------------
-- A TBL holds a list of rows plus one column summary per column.
-- The first row of any data source is the header. The header alone
-- decides each column's kind (NUM/SYM, see Col) and its role:
--
--     name ends in "!"      -> the class column   (cols.klass)
--     name ends in "+"/"-"  -> a goal to maximise/minimise (cols.y)
--     name ends in "X"      -> ignored
--     anything else         -> an input ("independent") column (cols.x)
--
-- Every column, whatever its role, is also in cols.all.

-- Tbl(source) -> TBL
--   source : either a list of rows, or an iterator function that
--            returns one row per call (e.g. csv(file)) and nil at the end.
--   The first row must be the header.
function Tbl(source)
  local nextRow = iter(source)          -- lists and iterators now look alike
  local header  = nextRow()             -- consume the header first

  local tbl = new(TBL, {
    rows = {},              -- every data row, in the order added
    mid  = nil,             -- cached centroid (see TBL:mids)
    cols = Cols(header),    -- the column summaries
  })

  -- Every remaining row is data.
  local row = nextRow()
  while row ~= nil do
    tbl:add(row)
    row = nextRow()
  end

  return tbl
end

-- Cols(names) -> COLS
--   Build a summary for every header name, and sort them into roles.
--
--   Fields of the result:
--     names  the original header (so we can clone the table later)
--     all    every column summary, indexed by position
--     x      the input columns
--     y      the goal columns
--     klass  the class column, if any
function Cols(names)
  local all   = {}
  local x     = {}
  local y     = {}
  local klass = nil

  for position, name in ipairs(names) do
    local column = Col(name, position)
    all[position] = column

    local isClass  = name:find"!$"
    local isGoal   = name:find"[+-]$"
    local isIgnored = name:sub(-1) == "X"

    if isClass then
      klass = column
    elseif isGoal then
      y[#y + 1] = column
    elseif not isIgnored then
      x[#x + 1] = column
    end
  end

  return new(COLS, {names = names, all = all, x = x, y = y, klass = klass})
end

-- COLS:add(row, increment?) -> row
--   Feed each cell of `row` to the summary of its column.
--   increment = -1 forgets the row instead.
function COLS.add(self, row, increment)
  for _, column in ipairs(self.all) do
    column:add(row[column.at], increment)
  end
  return row
end

-- TBL:add(row) -> row
--   Store the row and update every column summary.
--   The cached centroid is now out of date, so we clear it.
function TBL.add(self, row)
  self.cols:add(row)
  self.rows[#self.rows + 1] = row
  self.mid = nil
  return row
end

-- TBL:clone(rows?) -> TBL
--   A new table with the same header but fresh, empty summaries,
--   then filled with `rows` (if given).
--
--   If this table has a `model` (an external function that labels rows
--   on demand; see TBL:label), the clone shares it, so rows in the
--   clone can still be labelled.
function TBL.clone(self, rows)
  local fresh = Tbl({self.cols.names})   -- header only, no data yet
  for _, row in ipairs(rows or {}) do
    fresh:add(row)
  end
  fresh.model = self.model
  return fresh
end

-- TBL:mids() -> row
--   The centroid of the table: the middle (mean or mode) of every
--   column. Computed once and cached until the rows change.
function TBL.mids(self)
  if self.mid == nil then
    local centroid = {}
    for _, column in ipairs(self.cols.all) do
      centroid[#centroid + 1] = column:mid()
    end
    self.mid = centroid
  end
  return self.mid
end

-------------------------------------------------------------------------------
-- FORGETTING
-------------------------------------------------------------------------------
-- Summaries can SUBTRACT as well as add, so removing a row is as cheap
-- as adding one. This is what lets the discretizer (see NUM.cuts) score
-- every possible split point in ONE pass over sorted data:
--
--     left  = the summary of everything so far   (grows one row at a time)
--     right = total - left                       (no need to rebuild it)

-- NUM - NUM -> NUM          (Lua calls this for the `-` operator)
--   Given `total` and a `part` of it, return a new NUM summarising
--   what is left, i.e. total with the part removed.
--
--   Mean:  (n_total*mu_total - n_part*mu_part) / n_rest
--   m2:    the "parallel variance" formula (Chan et al.) run backwards:
--          m2_rest = m2_total - m2_part - d^2 * n_total * n_part / n_rest
--          where d = mu_part - mu_total.
function NUM.__sub(total, part)
  local restCount = total.n - part.n
  if restCount < 1 then
    return Num(total.name, total.at)   -- nothing left: an empty summary
  end

  local meanGap  = part.mu - total.mu
  local restMean = (total.n * total.mu - part.n * part.mu) / restCount
  local restM2   = total.m2 - part.m2
                   - meanGap * meanGap * total.n * part.n / restCount

  return new(NUM, {
    name   = total.name,
    at     = total.at,
    heaven = total.heaven,
    n      = restCount,
    mu     = restMean,
    m2     = max(0, restM2),
  })
end

-- SYM - SYM -> SYM          (Lua calls this for the `-` operator)
--   Given `total` and a `part` of it, return a new SYM whose counts
--   are total's counts minus part's counts (keeping only positives).
function SYM.__sub(total, part)
  local rest = Sym(total.name, total.at)
  for symbol, totalCount in pairs(total.has) do
    local remaining = totalCount - (part.has[symbol] or 0)
    if remaining > 0 then
      rest.has[symbol] = remaining
      rest.n = rest.n + remaining
    end
  end
  return rest
end

-- NUM:reset() -- back to an empty summary.
function NUM.reset(self)
  self.n  = 0
  self.mu = 0
  self.m2 = 0
end

-- SYM:reset() -- back to an empty summary.
function SYM.reset(self)
  self.n   = 0
  self.has = {}
end

-- TBL:sub(row) -> row
--   Forget a row: un-count it from every column and remove it from
--   the row list.
--
--   If that empties the table, every column is explicitly reset. After
--   many adds and subtracts, floating-point error can leave a mean of
--   0.0000001 instead of 0; resetting guarantees a truly fresh start.
function TBL.sub(self, row)
  self.cols:add(row, -1)
  self.mid = nil

  for position, storedRow in ipairs(self.rows) do
    if storedRow == row then          -- same table object, not just equal cells
      table.remove(self.rows, position)
      break
    end
  end

  if #self.rows == 0 then
    for _, column in ipairs(self.cols.all) do
      column:reset()
    end
  end

  return row
end

-- adds(source?, summary?) -> summary
--   Feed every value from a list (or iterator) into a summary and
--   return it. If no summary is given, a new NUM is used, so
--   adds({1,2,3}) is a quick way to get the mean/sd of some numbers.
function adds(source, summary)
  summary = summary or Num()
  for value in iter(source or {}) do
    summary:add(value)
  end
  return summary
end

-------------------------------------------------------------------------------
-- DISTANCE
-------------------------------------------------------------------------------
-- Turn "how different are these two rows?" into one number in 0..1.
--
--   * Each column reports a gap between two cells, on 0..1.
--   * `minkowski` combines those gaps into one 0..1 distance.
--   * `distx` measures rows by their INPUT columns (what they look like).
--   * `disty` measures one row by its GOAL columns: how far is it from
--     "heaven", the ideal value of every goal? 0 = perfect.
--
-- `disty` is also the place where unlabelled rows get labelled, by
-- asking an external model (see TBL:label).

-- SYM:dist(a, b) -> 0 or 1
--   Two symbols are either the same (0) or different (1).
--   If both are unknown we assume the worst: maximally different.
function SYM.dist(self, a, b)
  if a == "?" and b == "?" then
    return 1
  end
  if a ~= b then
    return 1
  else
    return 0
  end
end

-- NUM:dist(a, b) -> number in 0..1
--   Normalise both numbers to 0..1 and take the absolute difference.
--
--   If ONE of them is unknown, we assume the worst case: put the
--   unknown one at whichever end (0 or 1) is furthest from the known
--   one. If BOTH are unknown, the gap is 1.
function NUM.dist(self, a, b)
  if a == "?" and b == "?" then
    return 1
  end

  a = self:norm(a)
  b = self:norm(b)

  if a == "?" then
    if b > 0.5 then a = 0 else a = 1 end
  end
  if b == "?" then
    if a > 0.5 then b = 0 else b = 1 end
  end

  return abs(a - b)
end

-- minkowski(columns, gapFunction) -> number in 0..1
--   Combine per-column gaps into one distance:
--
--       ( (sum of gap^p) / number_of_columns ) ^ (1/p)
--
--   p comes from the setting `the.p`. p=2 is Euclidean distance;
--   p=1 is Manhattan distance. Dividing by the column count keeps
--   the result on 0..1. (n starts at TINY so an empty column list
--   does not divide by zero.)
function minkowski(columns, gapFunction)
  local totalOfPowers = 0
  local count         = TINY
  for _, column in ipairs(columns) do
    count         = count + 1
    totalOfPowers = totalOfPowers + gapFunction(column) ^ the.p
  end
  return (totalOfPowers / count) ^ (1 / the.p)
end

-- TBL:distx(row1, row2) -> number in 0..1
--   Distance between two rows, using only the input (x) columns.
function TBL.distx(self, row1, row2)
  return minkowski(self.cols.x, function(column)
    return column:dist(row1[column.at], row2[column.at])
  end)
end

-- TBL:label(row) -> row
--   Fill in the goal values of an unlabelled row by asking this
--   table's model.
--
--   The model is a function   model(xValues, howManyGoals) -> list
--   It receives the row's input values and returns one value per goal.
--   Each returned value is written into the row AND added to that
--   goal column's summary.
function TBL.label(self, row)
  local xValues = {}
  for _, column in ipairs(self.cols.x) do
    xValues[#xValues + 1] = row[column.at]
  end

  local goalValues = self.model(xValues, #self.cols.y)

  for goalIndex, goalColumn in ipairs(self.cols.y) do
    row[goalColumn.at] = goalColumn:add(goalValues[goalIndex])
  end

  return row
end

-- TBL:disty(row) -> number in 0..1
--   "Distance to heaven": how far this row's goals are from ideal.
--   0 is the best possible row, 1 the worst.
--
--   For each goal: normalise the value to 0..1, then measure its gap
--   to that goal's heaven (0 for minimise, 1 for maximise).
--
--   If the table has a model and the row's goals are still unknown
--   ("?"), the row is labelled right here, on demand. That makes
--   every call to disty on a new row "cost" one label.
function TBL.disty(self, row)
  local firstGoal = self.cols.y[1]
  if self.model and row[firstGoal.at] == "?" then
    self:label(row)
  end

  return minkowski(self.cols.y, function(goalColumn)
    local normalised = goalColumn:norm(row[goalColumn.at])
    return abs(normalised - goalColumn.heaven)
  end)
end

-- TBL:Y() -> function(row) -> number
--   Package disty as a stand-alone function, handy for sorting:
--   keysort(rows, tbl:Y()) sorts rows best-first.
function TBL.Y(self)
  return function(row)
    return self:disty(row)
  end
end

-------------------------------------------------------------------------------
-- CLUSTERS
-------------------------------------------------------------------------------
-- Split rows in half, over and over, using two far-apart "poles".
--
-- The idea (the "FastMap" heuristic):
--   1. Pick a random row, find the row furthest from it: call it lo.
--   2. Find the row furthest from lo: call it hi.
--   3. lo and hi are roughly the two ends of the data's longest axis.
--      Project every row onto the line between them and sort.
--   4. The first half of that sort is the "lo" half.
--
-- It needs only distances between rows -- no centroids, no matrices --
-- so it is cheap enough to run on data nobody has labelled yet.

-- TBL:poles(rows, lo?, hi?) -> projector, lo, hi
--   Choose two far-apart rows (unless given), make sure lo is the
--   BETTER of the two (smaller disty), and return a function that
--   places any row on the lo..hi line.
--
--   The projector uses the cosine rule. With
--       a = dist(lo, row),  b = dist(hi, row),  c = dist(lo, hi)
--   the row's position along the lo->hi line is
--       (a^2 + c^2 - b^2) / (2c)
--   Small values are near lo (the good pole); big values near hi.
--
--   NOTE: comparing lo and hi calls disty, which may label them.
function TBL.poles(self, rows, lo, hi)
  -- The row in `rows` that is furthest from `anchor`.
  local function furthestFrom(anchor)
    local sortedByDistance = keysort(rows, function(other)
      return self:distx(other, anchor)
    end)
    return sortedByDistance[#sortedByDistance]
  end

  if lo == nil then
    local randomRow = rows[rand(#rows)]
    lo = furthestFrom(randomRow)
  end
  if hi == nil then
    hi = furthestFrom(lo)
  end

  -- Make lo the better (closer to heaven) of the two poles.
  if self:disty(lo) > self:disty(hi) then
    lo, hi = hi, lo
  end

  local poleGap = self:distx(lo, hi) + TINY

  local function project(row)
    local toLo = self:distx(lo, row)
    local toHi = self:distx(hi, row)
    return (toLo ^ 2 + poleGap * poleGap - toHi ^ 2) / (2 * poleGap)
  end

  return project, lo, hi
end

-- TBL:halve(rows?) -> lo, hi, loHalf, hiHalf
--   Split rows into two halves along the poles.
--   The poles are chosen from a random sample of `the.few` rows, to
--   keep the cost down on big tables. The first half is the one
--   nearer the better pole.
function TBL.halve(self, rows)
  rows = rows or self.rows

  local sample = some(rows, the.few)
  local project, lo, hi = self:poles(sample)

  local sortedRows = keysort(rows, project)
  local middle     = floor(#sortedRows / 2)
  local loHalf     = slice(sortedRows, 1, middle)
  local hiHalf     = slice(sortedRows, middle + 1)

  return lo, hi, loHalf, hiHalf
end

-- Node(tbl, rows?) -> NODE
--   Build a binary tree by halving recursively, until a node has fewer
--   than 2 * the.stop rows.
--
--   Fields of each node:
--     here   a TBL holding just this node's rows
--     a, b   the two poles used to split this node (if it was split)
--     lo     child node with the half nearer pole a (or nil at a leaf)
--     hi     child node with the half nearer pole b (or nil at a leaf)
function Node(tbl, rows)
  local function buildNode(nodeRows)
    local node = new(NODE, {
      here = tbl:clone(nodeRows),
      a = nil, b = nil, lo = nil, hi = nil,
    })

    if #nodeRows >= 2 * the.stop then
      local poleA, poleB, loHalf, hiHalf = tbl:halve(nodeRows)
      node.a = poleA
      node.b = poleB
      if #loHalf > 0 and #hiHalf > 0 then
        node.lo = buildNode(loHalf)
        node.hi = buildNode(hiHalf)
      end
    end

    return node
  end

  return buildNode(rows or tbl.rows)
end

-- NODE:leaf(row) -> NODE
--   Drop a row down the tree to a leaf. At each level, go to whichever
--   child's pole (a or b) is nearer to the row.
function NODE.leaf(self, row)
  local node = self
  while node.lo do
    local tbl       = node.here
    local distToA   = tbl:distx(row, node.a)
    local distToB   = tbl:distx(row, node.b)
    if distToA <= distToB then
      node = node.lo
    else
      node = node.hi
    end
  end
  return node
end

-------------------------------------------------------------------------------
-- ACQUIRE (active learning)
-------------------------------------------------------------------------------
-- Labelling a row (finding its goal values) is assumed to be expensive,
-- so we want to find good rows while labelling as few as possible.
--
-- The loop:
--   1. Label a few rows from the current pool.
--   2. Use the labelled rows to find a good pole and a bad pole.
--   3. Keep only the part of the pool nearest the good pole
--      (the fraction `the.keepf`), throwing away the rest unlabelled.
--   4. Repeat until the budget is spent or the pool is too small.
--
-- `labelled` is a plain list of rows that have been labelled so far.
-- If a pool runs dry while budget remains, `acquirer` reshuffles all
-- rows and starts another sweep, this time anchoring the poles on the
-- best and worst rows labelled so far.

-- TBL:acquire(pool, budget, labelled, lo?, hi?) -> labelled
--   One sweep of the loop above.
--     pool      the candidate rows for this sweep
--     budget    the most rows we may ever label (in total)
--     labelled  rows already labelled (this list is appended to)
--     lo, hi    optional fixed poles (from an earlier sweep)
function TBL.acquire(self, pool, budget, labelled, lo, hi)
  -- Rows we have already labelled, looked up by the row table itself.
  local alreadyLabelled = {}
  for _, row in ipairs(labelled) do
    alreadyLabelled[row] = true
  end

  while #pool >= 2 * the.leaf do
    -- How many new labels may we spend this round?
    local labelsLeftThisRound = min(the.more, budget - #labelled)

    -- The labelled rows that are in this pool, including any we are
    -- about to label now.
    local labelledInPool = {}

    for _, row in ipairs(pool) do
      if alreadyLabelled[row] then
        labelledInPool[#labelledInPool + 1] = row
      elseif labelsLeftThisRound > 0 then
        labelsLeftThisRound  = labelsLeftThisRound - 1
        alreadyLabelled[row] = true
        labelled[#labelled + 1]             = row
        labelledInPool[#labelledInPool + 1] = row
      end
    end

    if #labelled >= budget then
      return labelled                        -- budget spent: stop
    end

    -- Build poles from the labelled rows (only these have known goals),
    -- sort the pool from the good pole outward, keep the nearest part.
    local project = self:poles(labelledInPool, lo, hi)  -- first result only
    local sortedPool = keysort(pool, project)
    local keepCount  = max(1, floor(the.keepf * #pool))
    pool = slice(sortedPool, 1, keepCount)
  end

  return labelled
end

-- TBL:acquirer(budget) -> list of labelled rows, best first
--   Run sweeps of `acquire` until:
--     * the budget is spent, or
--     * every row has been labelled, or
--     * a sweep labelled nothing new (no progress).
--   After each sweep, the best and worst labelled rows become the fixed
--   poles for the next sweep.
function TBL.acquirer(self, budget)
  local labelled = {}
  local lo, hi   = nil, nil

  while true do
    local countBefore = #labelled
    labelled = self:acquire(shuffle(self.rows), budget, labelled, lo, hi)

    local budgetSpent  = #labelled >= budget
    local allLabelled  = #labelled >= #self.rows
    local noProgress   = #labelled == countBefore
    if budgetSpent or allLabelled or noProgress then
      break
    end

    local bestFirst = keysort(labelled, self:Y())
    lo = bestFirst[1]               -- best row seen so far
    hi = bestFirst[#bestFirst]      -- worst row seen so far
  end

  return keysort(labelled, self:Y())
end

-------------------------------------------------------------------------------
-- DISCRETIZE (finding good cuts)
-------------------------------------------------------------------------------
-- A "cut" is a test on one input column, like "Weight <= 3000" or
-- "origin == 2". It splits rows into two groups. A good cut makes each
-- group PURE in some score y (e.g. disty): low spread inside each group.
--
-- We score a cut by the size-weighted average diversity of its two
-- sides (see `val`); lower is better.
--
-- Candidates are represented as lists  {score, columnPosition, value}.
-- They are all handed to one "best-so-far" function made by
-- ezr-lib's `least()`, which remembers only the lowest-scoring one. So
-- no list of candidates is ever built.

-- val(a, b) -> number
--   Expected diversity after a split into summaries a and b:
--       (div(a)*n(a) + div(b)*n(b)) / (n(a) + n(b))
function val(a, b)
  local weightedA = a:div() * a.n
  local weightedB = b:div() * b.n
  return (weightedA + weightedB) / (a.n + b.n + TINY)
end

-- big(leftCount, total) -> boolean
--   True when both sides of a cut hold at least `the.leaf` rows.
--   Tiny groups are not worth splitting off.
function big(leftCount, total)
  return the.leaf <= leftCount and leftCount <= total - the.leaf
end

-- SYM:cuts(xyPairs, total, makeSummary, offer)
--   Candidate cuts for a symbolic column: one per distinct symbol,
--   "column == symbol" vs everything else.
--
--     xyPairs      list of {xValue, yValue}
--     total        summary of all the y values
--     makeSummary  function that makes an empty y summary (e.g. Num)
--     offer        the `least()` reducer; call offer{score, at, value}
function SYM.cuts(self, xyPairs, total, makeSummary, offer)
  -- Group the y values by their x symbol.
  local ySummaryPerSymbol = {}
  for _, pair in ipairs(xyPairs) do
    local symbol, yValue = pair[1], pair[2]
    local summary = ySummaryPerSymbol[symbol] or makeSummary()
    summary:add(yValue)
    ySummaryPerSymbol[symbol] = summary
  end

  -- A column with only one symbol cannot split anything.
  local symbolCount = 0
  for _ in pairs(ySummaryPerSymbol) do
    symbolCount = symbolCount + 1
  end
  if symbolCount <= 1 then
    return
  end

  for symbol, summary in pairs(ySummaryPerSymbol) do
    if big(summary.n, #xyPairs) then
      local everythingElse = total - summary
      offer{val(summary, everythingElse), self.at, symbol}
    end
  end
end

-- NUM:cuts(xyPairs, total, makeSummary, offer)
--   Candidate cuts for a numeric column: "column <= v" for every
--   boundary between distinct sorted x values.
--
--   One pass: walk the pairs in x order; `left` summarises every y so
--   far, and the right side is simply  total - left.
--
--   (The sort is essential: "total - left" only means "the right side"
--   when left is a prefix of the sorted order.)
function NUM.cuts(self, xyPairs, total, makeSummary, offer)
  table.sort(xyPairs, function(p1, p2) return p1[1] < p2[1] end)

  local left = makeSummary()
  for position, pair in ipairs(xyPairs) do
    left:add(pair[2])

    local isLast = position >= #xyPairs
    if not isLast then
      local xHere = pair[1]
      local xNext = xyPairs[position + 1][1]
      -- Only cut between DIFFERENT x values, and only if both sides
      -- are big enough.
      if xHere ~= xNext and big(position, #xyPairs) then
        local right = total - left
        offer{val(left, right), self.at, xHere}
      end
    end
  end
end

-- TBL:cuts(rows, column, Y, makeSummary, offer)
--   Offer every candidate cut of one column.
--   Rows whose cell in this column is unknown ("?") are skipped.
--     Y  function(row) -> the y score we want each side to be pure in
function TBL.cuts(self, rows, column, Y, makeSummary, offer)
  local xyPairs = {}
  for _, row in ipairs(rows) do
    local cell = row[column.at]
    if cell ~= "?" then
      xyPairs[#xyPairs + 1] = {cell, Y(row)}
    end
  end

  local total = makeSummary()
  for _, pair in ipairs(xyPairs) do
    total:add(pair[2])
  end

  column:cuts(xyPairs, total, makeSummary, offer)
end

-- TBL:bestcut(rows, Y, makeSummary, offer) -> {score, at, value} or nil
--   Offer the cuts of every input column, then ask `offer` for the
--   winner (the lowest score). nil if no cut qualified.
function TBL.bestcut(self, rows, Y, makeSummary, offer)
  for _, column in ipairs(self.cols.x) do
    self:cuts(rows, column, Y, makeSummary, offer)
  end
  return offer()          -- calling the reducer with no args reads the champion
end

-- TBL:divide(rows, column, value) -> yesRows, noRows
--   Apply the test "column <= value" (NUM) or "column == value" (SYM).
function TBL.divide(self, rows, column, value)
  local yesRows = {}
  local noRows  = {}
  for _, row in ipairs(rows) do
    if column:holds(row[column.at], value) then
      yesRows[#yesRows + 1] = row
    else
      noRows[#noRows + 1] = row
    end
  end
  return yesRows, noRows
end

-------------------------------------------------------------------------------
-- TREES
-------------------------------------------------------------------------------
-- A decision tree: split on the best cut, then split each side on ITS
-- best cut, and so on, down to depth `the.maxd`.
--
-- Also here: `walk` and `sides`, which visit every PRUNING of a grown
-- tree (every smaller tree you can get by turning subtrees into leaves).
--
-- Fields of each TREE node:
--   at     column position tested here (nil at a leaf)
--   v      the value tested against (nil at a leaf)
--   yes    subtree for rows that pass the test
--   no     subtree for rows that fail the test
--   mu     the middle y value of this node's rows (the leaf's "guess")
--   loss   the diversity of this node's y values (or, for a NUM y
--          summary, its mean -- see below)
--   val    the best (lowest) loss of any leaf at or below this node
--   leafs  how many leaves are at or below this node
--   here   a TBL of just this node's rows

-- Tree(tbl, rows, Y?, makeSummary?) -> TREE
--     Y            function(row) -> y score (default: tbl:Y(), i.e. disty)
--     makeSummary  function making an empty y summary (default: Num)
function Tree(tbl, rows, Y, makeSummary)
  Y           = Y or tbl:Y()
  makeSummary = makeSummary or Num

  local function grow(nodeRows, depth)
    -- Summarise this node's y values.
    local ySummary = makeSummary()
    for _, row in ipairs(nodeRows) do
      ySummary:add(Y(row))
    end

    -- For symbolic y (a SYM has a `has` field) the loss is entropy.
    -- For numeric y it is the mean: with Y = disty, a lower mean
    -- means rows closer to heaven, i.e. a better node.
    local loss
    if ySummary.has then
      loss = ySummary:div()
    else
      loss = ySummary:mid()
    end

    local node = new(TREE, {
      at = nil, v = nil,
      mu    = ySummary:mid(),
      leafs = 1,
      here  = tbl:clone(nodeRows),
      loss  = loss,
    })
    node.val = node.loss

    local bigEnough  = #nodeRows >= 2 * the.leaf
    local shallowEnough = depth < the.maxd
    if bigEnough and shallowEnough then
      local best = tbl:bestcut(nodeRows, Y, makeSummary, least())
      if best then
        local columnPosition = best[2]
        local cutValue       = best[3]
        local column         = tbl.cols.all[columnPosition]
        local yesRows, noRows = tbl:divide(nodeRows, column, cutValue)

        if #yesRows > 0 and #noRows > 0 then
          node.at    = columnPosition
          node.v     = cutValue
          node.yes   = grow(yesRows, depth + 1)
          node.no    = grow(noRows,  depth + 1)
          node.val   = min(node.yes.val, node.no.val)
          node.leafs = node.yes.leafs + node.no.leafs
        end
      end
    end

    return node
  end

  return grow(rows, 0)
end

-- TREE:leafed() -> TREE
--   A copy of this node with its subtrees cut off: a single leaf.
function TREE.leafed(self)
  return new(TREE, {
    at    = nil,
    mu    = self.mu,
    loss  = self.loss,
    val   = self.loss,
    leafs = 1,
    here  = self.here,
  })
end

-- TREE:walk(visit)
--   Call visit(prunedTree) for every pruning of this tree.
--
--   A leaf has one pruning: itself. An internal node's prunings are
--   every combination of (a pruning of yes) x (a pruning of no),
--   where each side may also be collapsed to a single leaf (`sides`).
function TREE.walk(self, visit)
  if self.at == nil then
    return visit(self)
  end

  self.yes:sides(function(yesVersion)
    self.no:sides(function(noVersion)
      visit(new(TREE, {
        at    = self.at,
        v     = self.v,
        here  = self.here,
        yes   = yesVersion,
        no    = noVersion,
        val   = min(yesVersion.val, noVersion.val),
        leafs = yesVersion.leafs + noVersion.leafs,
      }))
    end)
  end)
end

-- TREE:sides(visit)
--   Call visit on this node collapsed to one leaf, then on every
--   pruning of the node as it is.
function TREE.sides(self, visit)
  visit(self:leafed())
  if self.at ~= nil then
    self:walk(visit)
  end
end

-- TREE:leaf(tbl, row) -> number
--   Walk a row down the tree, following each test, and return the
--   `mu` of the leaf it lands in: the tree's guess for that row.
function TREE.leaf(self, tbl, row)
  local node = self
  while node.at do
    local column = tbl.cols.all[node.at]
    if column:holds(row[node.at], node.v) then
      node = node.yes
    else
      node = node.no
    end
  end
  return node.mu
end

-------------------------------------------------------------------------------
-- TREE DISPLAY
-------------------------------------------------------------------------------
-- Print one line per node:
--
--     marker  n  d2h  goal1-mean  goal2-mean ...   test-path
--
-- where n is the node's row count, d2h is its mu (mean distance to
-- heaven), then each goal column's mean, then the tree structure
-- drawn on the right.

-- TREE:leaves(visit)
--   Call visit on every leaf below this node.
function TREE.leaves(self, visit)
  if self.at then
    self.yes:leaves(visit)
    self.no:leaves(visit)
  else
    visit(self)
  end
end

-- TREE:gstr() -> string
--   This node's goal means, each right-aligned in 9 characters.
function TREE.gstr(self)
  local cells = {}
  for _, goalColumn in ipairs(self.here.cols.y) do
    cells[#cells + 1] = ("%9s"):format(show(goalColumn:mid()))
  end
  return table.concat(cells)
end

-- TREE:show(tbl)
--   Print the whole tree.
--   The leaf with the lowest mu is marked UP (best); the one with the
--   highest mu is marked DOWN (worst). At every split, the child with
--   the lower mu is printed first, so the best branch is always on top.
function TREE.show(self, tbl)
  -- Find the best and worst leaf scores.
  local lowestMu  = huge
  local highestMu = -huge
  self:leaves(function(leaf)
    lowestMu  = min(lowestMu,  leaf.mu)
    highestMu = max(highestMu, leaf.mu)
  end)

  local function printNode(node, indent, testText)
    -- Pick the marker for this line.
    local isLeaf = node.at == nil
    local marker
    if isLeaf and node.mu == lowestMu then
      marker = UP
    elseif isLeaf and node.mu == highestMu then
      marker = DOWN
    else
      marker = " "
    end

    print(("%s%4d %5.2f%s  %s"):format(
      marker, #node.here.rows, node.mu, node:gstr(), indent .. testText))

    if node.at then
      local column   = tbl.cols.all[node.at]
      local isSymbol = column.has ~= nil

      -- Describe a test as text, e.g. "Weight <= 3000".
      local function describe(operator)
        return column.name .. operator .. show(node.v)
      end

      -- The root has no test text, so its children are not indented.
      if testText ~= "" then
        indent = indent .. "|  "
      end

      local first, second
      if isSymbol then
        first  = {node.yes, " == "}
        second = {node.no,  " ~= "}
      else
        first  = {node.yes, " <= "}
        second = {node.no,  " >  "}
      end

      -- Better branch (lower mu) first.
      if second[1].mu < first[1].mu then
        first, second = second, first
      end

      printNode(first[1],  indent, describe(first[2]))
      printNode(second[1], indent, describe(second[2]))
    end
  end

  -- Header line: column titles.
  local titles = {}
  for _, goalColumn in ipairs(self.here.cols.y) do
    titles[#titles + 1] = ("%9s"):format(goalColumn.name)
  end
  print((" %4s %5s"):format("n", "d2h") .. table.concat(titles))

  printNode(self, "", "")
end

-------------------------------------------------------------------------------
-- SCORING
-------------------------------------------------------------------------------
-- How good was an answer, honestly?
--   * `wins` grades a row against the best row in the whole pool
--     (something only an all-seeing oracle could know).
--   * `holdout` makes a method earn that grade on rows it never saw
--     while learning.

-- TBL:wins(rows?) -> function(row) -> number in -100..100
--   Build a grader. For a row, it reports what percent of the gap
--   between the pool's MEDIAN row and the pool's BEST row was closed:
--       100 = as good as the best row in the pool
--         0 = no better than the median row
--   (negative = worse than the median; clamped at -100)
function TBL.wins(self, rows)
  local scores = sorted(map(rows or self.rows, self:Y()))
  local best   = scores[1]
  local median = scores[floor(#scores / 2) + 1]

  return function(row)
    local percent = 100 * (1 - (self:disty(row) - best) / (median - best + TINY))
    return max(-100, min(100, percent))
  end
end

-- TBL:holdout(method?) -> row
--   An honest test of a labelling method:
--     1. Shuffle, and split the rows into a train half and a test half.
--     2. Let `method` label rows from the train half, spending at most
--        (the.budget - the.check) labels. Default method: acquirer.
--     3. Grow a tree from those labelled rows.
--     4. Use the tree to rank the UNSEEN test rows; label only the top
--        `the.check` of them (these labels count against the budget).
--     5. Return the best of those checked rows.
function TBL.holdout(self, method)
  method = method or function(trainTbl, budget)
    return trainTbl:acquirer(budget)
  end

  local shuffledRows = shuffle(self.rows)
  local half         = floor(#shuffledRows / 2)
  local trainRows    = slice(shuffledRows, 1, half)
  local testRows     = slice(shuffledRows, half + 1)

  local labelled = method(self:clone(trainRows), the.budget - the.check)
  assert(#labelled + the.check <= the.budget)  -- total spend stays in budget

  local tree = Tree(self, labelled)

  local rankedTest = keysort(testRows, function(row)
    return tree:leaf(self, row)
  end)
  local topFew = slice(rankedTest, 1, the.check)

  local topFewBestFirst = keysort(topFew, self:Y())
  return topFewBestFirst[1]
end

-------------------------------------------------------------------------------
-- STATISTICS
-------------------------------------------------------------------------------
-- Is a difference between two samples real, or just noise?
--
-- Three cheap tests, each asking a different question:
--   cohen   Is the gap between the MEANS big, relative to the spread?
--   cliffs  Do values in one sample tend to beat values in the other?
--   ks      Is the biggest gap between the two CDFs significant?
--
-- `same` says two samples are the same only when ALL three agree.
-- `ranks` uses `same` to turn many treatments into ranks, where
-- statistically indistinguishable treatments share a rank.

-- cohen(xs, ys) -> number
--   Cohen's d: the absolute gap between the two means, measured in
--   units of the pooled standard deviation.
function cohen(xs, ys)
  local xSummary = adds(xs)
  local ySummary = adds(ys)
  local nx       = xSummary.n
  local ny       = ySummary.n

  local pooledVariance = ((nx - 1) * xSummary:div() ^ 2
                        + (ny - 1) * ySummary:div() ^ 2) / (nx + ny - 2)
  local pooledSd = sqrt(pooledVariance)

  return abs(xSummary.mu - ySummary.mu) / (pooledSd + TINY)
end

-- ks(xs, ys) -> number                 (xs and ys must be SORTED)
--   Kolmogorov-Smirnov statistic: the biggest vertical gap between the
--   two empirical CDFs, divided by sqrt((nx+ny)/(nx*ny)) so it can be
--   compared against a fixed critical value (1.36 for 95% confidence).
--
--   We walk both sorted lists together, one distinct value at a time,
--   moving past every copy of that value in both lists before measuring
--   the gap (so ties are handled correctly).
function ks(xs, ys)
  local nx, ny   = #xs, #ys
  local biggestGap = 0
  local xSeen, ySeen = 0, 0      -- how many items of each list are <= current value

  while xSeen < nx and ySeen < ny do
    local value = min(xs[xSeen + 1], ys[ySeen + 1])
    while xSeen < nx and xs[xSeen + 1] == value do
      xSeen = xSeen + 1
    end
    while ySeen < ny and ys[ySeen + 1] == value do
      ySeen = ySeen + 1
    end
    biggestGap = max(biggestGap, abs(xSeen / nx - ySeen / ny))
  end

  return biggestGap / ((nx + ny) / (nx * ny)) ^ 0.5
end

-- cliffs(xs, ys) -> number in 0..1     (xs and ys must be SORTED)
--   Cliff's delta: over every pair (x, y), how much more often is
--   x > y than x < y? 0 = perfectly balanced; 1 = one sample always wins.
--
--   Instead of comparing all nx*ny pairs, we exploit the sort: as x
--   increases, the number of ys below x (countBelow) and the number
--   of ys at or below x (countAtOrBelow) can only go up, so each
--   pointer moves forward only.
function cliffs(xs, ys)
  local greater, less = 0, 0
  local countBelow, countAtOrBelow = 0, 0

  for _, x in ipairs(xs) do
    while countBelow < #ys and ys[countBelow + 1] < x do
      countBelow     = countBelow + 1
      countAtOrBelow = countBelow
    end
    while countAtOrBelow < #ys and ys[countAtOrBelow + 1] == x do
      countAtOrBelow = countAtOrBelow + 1
    end
    greater = greater + countBelow                 -- ys strictly below x
    less    = less + #ys - countAtOrBelow          -- ys strictly above x
  end

  return abs(greater - less) / (#xs * #ys)
end

-- same(xsSorted, ysSorted, cohenLimit?, ksLimit?, cliffsLimit?) -> boolean
--   Two samples count as "the same" only if every test is below its
--   threshold. Defaults: Cohen 0.35, Cliff's 0.195, KS 1.36.
--   Lua's `and` stops at the first false, so the cheapest tests run
--   first and the rest are skipped once one says "different".
function same(xsSorted, ysSorted, cohenLimit, ksLimit, cliffsLimit)
  if cohen(xsSorted, ysSorted) > (cohenLimit or 0.35) then
    return false
  end
  if cliffs(xsSorted, ysSorted) > (cliffsLimit or 0.195) then
    return false
  end
  return ks(xsSorted, ysSorted) <= (ksLimit or 1.36)
end

-- ranks(results, biggerIsBetter?) -> {winners = list, ranks = dict}
--   results : dict mapping treatment name -> list of numbers
--
--   1. Sort treatments by their MEDIAN, best first (smallest first,
--      unless biggerIsBetter is true).
--   2. Walk down that order. Each treatment shares the rank of the
--      current group leader if `same` says they are indistinguishable;
--      otherwise it starts a new group with the next rank number.
--   3. Rank 0 is the best group; its members are the winners.
function ranks(results, biggerIsBetter)
  local function median(sortedList)
    return sortedList[floor(#sortedList / 2) + 1]
  end

  local sortedResults = {}
  for name, values in pairs(results) do
    sortedResults[name] = sorted(values)
  end

  local direction
  if biggerIsBetter then
    direction = -1
  else
    direction = 1
  end

  local namesBestFirst = keysort(keys(sortedResults), function(name)
    return direction * median(sortedResults[name])
  end)

  local rankOf      = {}
  local winners     = {}
  local currentRank = -1
  local groupLeader = nil

  for _, name in ipairs(namesBestFirst) do
    local startsNewGroup = groupLeader == nil
      or not same(sortedResults[groupLeader], sortedResults[name])
    if startsNewGroup then
      currentRank = currentRank + 1
      groupLeader = name
    end

    if currentRank == 0 then
      winners[#winners + 1] = name
    end
    rankOf[name] = currentRank
  end

  return {winners = winners, ranks = rankOf}
end

-------------------------------------------------------------------------------
-- EXPORT
-------------------------------------------------------------------------------
-- Return the private environment table: everything defined above with
-- `function Name` (or `Name = ...`) is part of this module.
return _ENV
