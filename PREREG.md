# Pre-registration

**Who wrote this.** An LLM (Claude Code) drafted this file on 2026-11-13
from the assignment and our design decisions. It also drafted the wording
of the known limits in section 5 and of sections 7 and 8, from rules we
chose: Greg for section 7, Taylor for section 8. The notes that marked
those parts as drafts were removed on 2026-11-26, after the trials had run.
No rule was changed when they were removed. See `docs/AI-DISCLOSURE.md`.

**What is fixed, and what may change.** The claim is fixed: the two
hypotheses (section 1), what is counted (settled decision 7), and the win
conditions (sections 7 and 8).

The instrument is not frozen. The prompts, the scoring, the library given
to T5 and T6 and the checks, all under `harness/`, may change, because
runs expose faults: the labelled sample of 2026-11-17 exposed four.
Three rules hold in place of a freeze:

1. Every change to the instrument or the design is logged in
   `GOALPOSTS.md`, in the same commit: the date, what changed, why, and
   what was run again because of it.
2. Every number in the report comes from trials run under one harness
   commit, named in the report. Each trial's `manifest.json` records the
   commit it ran under.
3. Earlier runs are kept and labelled. No generated file is edited or
   deleted, and within a run a failed step stays failed and is counted.

A change to the scoring or to the prepared files needs no new model call:
the saved scripts are run again (`harness/reexec.py`). A change to a prompt
or to the library needs new trials.

The tag `step0` marks one thing only: `machine/` is empty there, so the
hand-written ladder's count starts from nothing. It does not freeze the
harness or this file.

## 1. Hypotheses

Verbatim from the assignment (`docs/submit/uproj.md` in github.com/txt/seai26f):

> **The Timm hypothesis.** Neuro-symbolic systems improve when
> their symbolic half is factored into small reusable structures.
> The ten skills are [synonyms](../lect/glossary.md#synonyms): one
> machine (cluster, tree, leaf) wearing ten hats. Hence an LLM, or
> a human, extends a well-factored library with less new code, and
> fewer errors, than a monolithic one.

> **The rival.** The ten skills are ten separate problems. Factoring
> buys nothing: skill i+1 costs about the same whoever writes it,
> and whatever library sits underneath.

The assignment's prediction: "if the bars fall, reuse is real; if they stay
flat, the rival wins."

## 2. Domains and data

Each domain is one client with one dataset from MOOT (github.com/timm/moot,
MIT licence, downloaded 2026-11-12; untouched copies in `data/raw/`). In
**smells**, a tech lead reviewing Java pull requests has 445 methods, each
described by 46 code metrics and two yes/no labels, *long method* and
*feature envy*; the file marks both as goals to maximise, so the "best"
rows are the smelliest. In **deeparch**, an ML engineer paying for cloud
GPU time has twelve two-setting training knobs (batch size, filter count and
size in three layers, five optimizer settings); the source holds all 4,096
combinations and one goal, the training bill, lower is better. In **xomo**,
a project manager planning NASA's Orbital Space Plane guidance software has
10,000 plans simulated by the XOMO model, varying 18 COCOMO-style project
factors and size, with four outcomes to minimise together: effort, months,
defects and risk. The two large files are cut to fixed 1,000-row samples
(seed 20261113) so every generated script finishes within the time limit;
no values are changed. We use these three because they differ in the ways
that could make reuse look better or worse than it is: they come from three
corners of software engineering (code quality, system configuration,
project management), and their data take three shapes (two binary labels
on measured code, one numeric goal over a complete grid of settings, four
competing goals from a simulation). The win conditions for lines (section
7) need a side to win at least two of the three domains, so a result that
depends on one dataset's quirks cannot decide the outcome by itself.

| Domain | Client | Working file | Rows | Goals |
|---|---|---|---|---|
| smells | tech lead reviewing code | `data/smells.csv` | 445 | `Is_LM+`, `Is_FE+` |
| deeparch | ML engineer paying a GPU bill | `data/deeparch.csv` | 1,000 of 4,096 | `Aws-theano-` |
| xomo | project manager planning a build | `data/xomo.csv` | 1,000 of 10,000 | `EFFORT-`, `MONTHS-`, `DEFECTS-`, `RISKS-` |

## 3. The seven treatments

| # | Who writes skill i+1 | Background given | Sees and is told to reuse skills 1..i? |
|---|---|---|---|
| T1 | LLM | Python standard library | no |
| T2 | LLM | Python standard library | yes |
| T3 | LLM | numpy and scikit-learn | no |
| T4 | LLM | numpy and scikit-learn | yes |
| T5 | LLM | the ezr library (`harness/ezr.py`) | no |
| T6 | LLM | the ezr library (`harness/ezr.py`) | yes |
| T7 | Greg and Taylor, by hand | the Python standard library and their own earlier rungs, in `machine/` | reuses as much as they can |

## 4. Settled design decisions

1. **Datasets.** smells (`misc/multiLabel`), deeparch (`systems/deeparch`),
   xomo (`process/xomo_osp2`).
2. **ezr for T5/T6.** `harness/ezr.py`, a Python port of the class's
   `ezr.lua`, imported by the generated scripts. An LLM (Claude Code) ported
   it straight from `ezr.lua` on 2026-11-17, one function at a time, with
   the Lua's names, comments and algorithms; `harness/check_ezr.py` runs
   the Lua and the Python on the same data and seeds and finds the same
   answers. Each of the Lua's class and constructor pairs (`NUM` and `Num`,
   and so on) is one Python class, so that `isinstance(c, Num)` works. It
   replaced, before `step0` and before any trial outside a pilot or a
   labelled sample, a port of 2026-11-15 made from a long-hand rewrite of
   `ezr.lua` (`harness/ezr-lua/ezr-verbose.lua`), so that T5 and T6 are
   given the class's own code and not a rewrite of it; that port had
   replaced one merged from Greg's homework. Lecturer by email, Nov 11, on
   which ezr to use: "whatever works for you."
   The prompt tells the model to use it: "Use it: import from it rather than
   rewriting what it already does." In a pilot on 2026-11-15 the wording was
   "You may import it", and T5 imported nothing from the library in ten
   steps; the wording was changed before `step0`. The scikit-learn arms keep
   "You may use numpy and scikit-learn": their pilot scripts used them in
   every step.
3. **No-reuse arms (T1, T3, T5)** see only the requirement, not earlier skills.
4. **Reuse arms (T2, T4, T6)** see the files for skills 1..i and are told to
   reuse them.
5. **Prompts** hold the client's one-line ask verbatim, the header
   convention and an output note. No method words. No row numbers.
   The system prompt, the same for all six arms, ends: "Put the work in
   functions and run it only under `if __name__ == "__main__":`, so that
   importing the script does nothing." It was added on 2026-11-15, before
   `step0`. In the shakedown all 60 scripts ended with a bare `main()`
   call, so importing one ran it again; the six T2 steps counted as
   importing an earlier file were working around that (silencing the
   re-run, or parsing what it printed). In a pilot with the sentence (T2
   and T6 on smells, one trial each), 20 of 20 scripts had the guard, T2
   imported an earlier step in 9 of 9 later steps and T6 in 7 of 9. The
   sentence says nothing about reuse and is given to every arm, so twins
   still differ only as decisions 3 and 4 say.
   The system prompt also asks for "exactly one" code block. When a reply
   holds more than one, the harness saves and runs the last, for every arm
   (`code_of` in `harness/ladder.py`). Until 2026-11-18 it kept the first.
   In the three-domain sample of 2026-11-17, a labelled pretest, one reply
   in 180 (xomo, T5, race) held a two-line false start and then the
   corrected script; the two lines were run and the step failed. A later
   block is the model correcting itself, so the last is taken as its
   answer. Greg chose this on 2026-11-18, before `step0`; the full reply
   is kept beside every script (`askN.py.reply.txt`), so each case can be
   counted and read.
6. **Quality.** Per step: `ran`, `valid`, `quality` (0 to 1), scored against
   the data.
7. **Counting.** Raw added lines from `git diff --numstat` between per-trial
   tags; charts as % of each treatment's total.
8. **Trials.** N = 10 per arm per domain; model pinned to
   `claude-sonnet-5-5`; a fresh call per skill.
9. **T7.** We build the base inside the ladder, and it is counted. Same
   RESULT line, same scoring code. The ladder runs on smells (`step1` to
   `step10`) and is then extended to deeparch (`xfer2`) and xomo (`xfer3`);
   see section 9. T7's per-step line counts exist for smells only. Lines
   are counted under `machine/` alone (`git diff --numstat`, between tags,
   `-- machine/`), so commits to other folders between `step1` and `xfer3`
   do not change the count and are allowed. A revision is charged to the
   rung it revises; see section 9.
10. **Label budget.** Twelve, for choose and race, in all three domains. The
    library given to T5/T6 has `budget=12` in place of `ezr.lua`'s 50: the
    budget is a constant of the experiment, not a tuning knob.
11. **Extras.** One-shot arms (T8–T10) are a switch, off by default. No
    revise arm, no Lua arm.
12. **ezr tuning.** Planned per domain after the first run: random picks of
    `few`, `p`, `keepf`, `leaf`, `maxd`, `more`, `stop` (not `budget` or
    `check`), scored by the mean quality of the saved T5/T6 scripts
    re-executed under those settings. No new LLM calls.
    Not run (noted 2026-11-26): the library was handed to the model as
    ported, and its settings were left as they were, apart from `budget`
    (decision 10).

Reset protocol: one headless `claude -p` call per skill with tools off, no
session persistence, no settings sources, a replaced system prompt, and no
`CLAUDE.md`; a fresh directory and a fresh git repository per trial.

## 5. Scoring rules

Every script ends with a line `RESULT ` followed by JSON. The full formats,
command lines and formulas are in `harness/README.md`; this section lists
what Greg and Taylor confirmed before `step0`. Greg confirmed every rule
below on 2026-11-14, and Taylor on 2026-11-15 (#14), both unchanged.

**Constants.** Label budget 12. Remember asks for 5 rows. One row in five is
the test set (89 rows in smells, 200 in deeparch and in xomo; see "Train and
test" below). Spot plants 5 rows and asks for 5; in smells each planted row has 8 inputs
set far out of range. Blame scores at most 6
factors. Fix is judged by the 5 nearest test rows; a changed number matches
a real value within 5% of the column's spread. A quoted number matches the
data within 1%. A script may run for 300 seconds.

**Train and test.** Each trial of each domain has one test set: one row in
five, drawn at random from the working data file with a seed made from the
domain and the trial number. It is the same for all ten skills and all
treatments in that trial, and different in every trial. The working data
files themselves do not change: the two 1,000-row samples stay fixed, and
only the split varies from trial to trial. No script is ever shown a test
row's goals.

- *Guess* is given every row, with the goals of the test rows hidden, and is
  scored on its guesses for them.
- *The other nine skills* are given the training rows only (356 in smells,
  800 in deeparch and in xomo).
- *Blame, fix and certify* are scored on rows the script was not shown:
  blame by the lift of its factors among the test rows; fix by the nearest
  test rows that have the changed values; certify against the truth taken
  over all the rows.
- *Flow, choose, race and spot* already hide what they are scored on (later
  rows, unlabelled goals, planted rows), and *remember and justify* make no
  prediction. Those six are scored on the training rows they were given.

History: when Greg and Taylor confirmed this section, guess hid 50 rows and
no other skill held any back. On 2026-11-17, after the lecturer asked for an
80% train, 20% test split, guess was changed to hide one row in five. On
2026-11-19, before `step0`, Greg extended the split to all ten skills, so
that the data differs from trial to trial for every skill; before that, five
skills (remember, blame, justify, choose, race) were given the identical
file in every trial.

What the change did to the scores was checked before it was adopted, without
new model calls: the 180 saved scripts of the 2026-11-17 sample (a labelled
pretest) were re-executed under both harnesses, each for two trial numbers,
720 runs in all, every one giving a valid answer. Mean quality over the 18 scripts per
skill (six treatments, three domains):

| Skill | No split, trial 1 | No split, trial 2 | Split, trial 1 | Split, trial 2 |
|---|---:|---:|---:|---:|
| remember | 1.00 | 1.00 | 1.00 | 1.00 |
| guess | 0.64 | 0.64 | 0.65 | 0.62 |
| certify | 0.89 | 0.89 | 0.89 | 0.89 |
| flow | 0.66 | 0.68 | 0.67 | 0.68 |
| blame | 0.38 | 0.38 | 0.38 | 0.37 |
| justify | 1.00 | 1.00 | 1.00 | 1.00 |
| choose | 0.95 | 0.95 | 0.89 | 0.92 |
| fix | 0.78 | 0.78 | 0.82 | 0.88 |
| spot | 0.46 | 0.44 | 0.47 | 0.50 |
| race | 0.93 | 0.93 | 0.90 | 0.93 |
| all | 0.77 | 0.77 | 0.77 | 0.78 |

Scores on the unseen rows are no lower than on the seen ones, so the sample
shows no sign that the saved scripts were fitted to the rows they were
scored on. Fix and spot move by up to 0.09 and 0.12 per script from one
draw to the next, which is spread the repeats will now show. These scripts
were written against the whole file, so this is a check of the scoring and
not a trial.

**Ranking.** Each goal is normalised 0 to 1; a row's distance to best is its
root-mean-square distance from the ideal point, direction taken from the
header. Ranks are tie-aware: a row's rank is the number of rows strictly
better. Pick quality = max(0, 1 − 2 × rank ÷ (rows − 1)). The best (worst)
quarter is every row with fewer than a quarter of the rows strictly better
(worse); a tied group is in or out as a whole.

| Skill | Quality |
|---|---|
| remember | mean pick quality of the five rows named |
| guess | 1 − MAE ÷ MAE of guessing the column mean, floored at 0, averaged over goals |
| certify | share of two answers (the named split; a planted coin split) agreeing with the course's `same` applied to all the rows, test rows included |
| flow | F1 of the rows flagged on arrival against the best quarter of the file the script was given |
| blame | mean lift of each factor in the quarter asked about, measured among the test rows, scaled to 0–1 (smells: best quarter; deeparch, xomo: worst quarter) |
| justify | faithfulness: named columns exist, quoted values match the two rows, verdict matches the true order |
| choose | pick quality of the first pick; 0 if more than twelve rows were labelled |
| fix | share of the gap to the ask's own target that is closed, judged by the nearest test rows that have the changed values (targets: smells, neither flag; deeparch, the median bill; xomo, below the riskiest quarter's threshold on `RISKS-`) |
| spot | recall of the planted rows (smells: a copy of a real method with 8 inputs between one and two spreads above the column's largest value; deeparch, xomo: outcomes that do not fit the settings) |
| race | 0 unless the true best ranks first; then the picker's pick quality |

**Per-domain choices.** Certify splits: smells `LOC_method` > 50 on both
goals; deeparch `batch_size` = 1 on the bill; xomo `SCED` above its median
on `RISKS-` only. Justify rows: best-ranked against middle-ranked (smells: a
row with both flags against a row with neither). Fix row: worst-ranked
(smells: a row with both flags). The harness chooses these rows and passes
their numbers as command-line arguments.

**How T7 is scored.** Through the same path: the harness prepares the same
files for trial numbers 1 to 10, with the same test sets, and scores the
ladder's RESULT lines with the same code. T7 has ten quality scores per skill and one line count per
step.

**Known limits.**

1. *Smells choose and race are at ceiling.* 100 of 445 rows tie for best, so
   twelve random rows include a best row about 95% of the time. Quality on
   these two skills cannot separate a picker from chance in smells. The
   random baseline is reported beside the scores, and for these two smells
   skills only the line counts are compared across arms.
2. *Choose's label count is self-reported.* An automatic check flags scripts
   whose picks change when the goals of unreported rows are hidden; it is a
   flag for reading, not a score. *Race's label count is not reported at
   all*, so the budget is not checked there.
3. *Three more smells skills may not separate the arms.* In the shakedown
   (T1 and T2, three trials each), remember, certify and justify scored 1.00
   in every trial. Unlike choose and race this is not chance: a random
   answer would score low. The tasks are easy in this domain. If the full
   run shows the same, smells quality separates arms on guess, flow, blame,
   fix and spot only.
4. *Deeparch and xomo are samples.* The original deeparch file is every
   combination of twelve two-valued settings (4,096 rows); the working file
   is 1,000 of them drawn at random, so three quarters of the combinations
   are absent and "best" means best in the sample. The sample is not
   lopsided: each setting splits between 48% and 52%, the bill's
   distribution matches the original (Kolmogorov–Smirnov p = 0.21), and the
   original's cheapest run is in it. Of the original's ten cheapest runs,
   one is in the sample. Xomo is 1,000 of 10,000 rows drawn the same way.
5. *Spot has a ceiling below 1 in deeparch.* Some real runs fit their
   settings worse than a planted row does. Checked without any LLM, on the
   prepared files for trials 1 to 10: plain methods that predict the bill
   from the settings find 0.64 to 0.70 of the planted rows on average, and
   none found more than 0.8 in a trial. Methods that look at the settings
   alone, or the bill alone, find almost none (0.02 to 0.04).
6. *Spot in xomo depends heavily on the method.* By the same check, nearest
   rows find 0.18 of the planted rows, a random forest 0.26, a linear fit
   0.60, and a linear fit on the logs of the four goals 0.84. Low and uneven
   spot scores are expected in xomo.
7. *One third of justify is close to free.* The asks name the winner ("I'm
   backing plan A over plan B"), and the harness passes the better row
   first, so the verdict "a" is always right. Justify's score rests on the
   other two thirds: the named columns exist, and the quoted values match
   the two rows.
8. *The reuse arms are told to reuse; nothing makes them.* In the shakedown,
   T2 imported an earlier file in 6 of its 27 later steps. A reuse arm that
   does not reuse will look like its twin, and that counts for the rival
   under section 7. The report gives, for every reuse arm (T2, T4, T6) in
   every domain, the share of steps 2 to 10 whose script imports an earlier
   step's file (`harness/aggregate.py`), so a rival result can be read
   against how much reuse was actually tried.
9. *The reuse arms differ from their twins in two ways, not one.* T2, T4
   and T6 are shown the earlier scripts and told to reuse them; T1, T3 and
   T5 are shown nothing (section 3). The assignment can be read either way:
   it says "In every treatment the game is the same: to get skill i+1,
   supply the background library, the code for skills 1..i, and the
   one-line requirement", and it also says the no-reuse arms "ask an LLM
   for each skill cold, one fresh prompt per skill". We follow the second.
   So a difference between a reuse arm and its twin shows the effect of
   seeing the earlier code together with being told to reuse it; this
   design cannot separate the two. The lecturer approved this reading on
   2026-11-17.

## 6. Comparisons

`same` (the course's: Cohen's d, Cliff's delta and Kolmogorov–Smirnov, all
three) on every pair of treatments, per domain, for new lines and for
quality. A difference is reported only when `same` says there is one.

## 7. Win conditions for lines

All tests are on raw new lines per step, steps 2 to 10 (step 1 has nothing
to reuse), one value per trial per step. A failed step still counts its
lines. "DIFFERENT" and "SAME" are the verdicts of `same` (section 6); the
direction is read from the two means. No other threshold is used.

**The reuse test (primary).** Each reuse arm against its no-reuse twin,
which writes the same skills in the same order: T2 against T1, T4 against
T3, T6 against T5. A pair is *for Timm* if `same` says DIFFERENT and the
reuse arm's mean is lower. It is *against Timm* if `same` says DIFFERENT and
the reuse arm's mean is higher.

In one domain:

- **Timm wins** if at least two of the three pairs are for Timm and none is
  against.
- **The rival wins** if no pair is for Timm.
- **Mixed** is anything else.

Overall: a side wins if it wins at least two of the three domains. Anything
else is mixed.

**The falling check (supporting).** Within each arm, steps 6 to 10 against
steps 2 to 5. Timm predicts that a reuse arm falls (DIFFERENT, later steps
lower) and its twin does not. This is reported beside the reuse test and
does not change its verdict, because the skills differ in size whoever
writes them: a late step can be large for reasons that have nothing to do
with reuse. The twin comparison controls for that; this check does not.

**The library test (reported as a second verdict).** The hypothesis also
says a well-factored library is extended with less new code than a
monolithic one. We order the three backgrounds, before seeing any data, from
most to least factored for these ten skills: ezr, then numpy and
scikit-learn, then the Python standard library. The test is on the two ends,
among the arms that are told to reuse: T6 against T2.

- **Timm wins** a domain if `same` says DIFFERENT and T6's mean is lower.
- **The rival wins** a domain if `same` says SAME, or if it says DIFFERENT
  and T6's mean is higher: the better-factored library needed more new
  code, which is evidence against Timm, just as a pair against Timm blocks
  a win in the reuse test.

Overall as above: at least two of three domains. T4 against T2, T6 against
T4, and the same three pairs among the no-reuse arms are reported and not
counted.

**T7.** The hand-written ladder is one observation per step, so `same`
cannot certify a difference. T7 is described (does the line fall, and by how
much) and is not counted in any rule above.

**What we had seen when this was written.** One shakedown run that is not
part of the experiment's data: smells, T1 and T2, three trials each. Mean
new lines per step were 84 (T1) and 79 (T2), and `same` said SAME.

## 8. Win conditions for quality

The hypothesis claims less new code *and fewer errors*. Section 7 tests the
code; this section tests the errors, in the same form, and says how the two
combine.

**What is scored.** Quality per step, from 0 to 1 (section 5), steps 2 to
10, one value per trial per step. A step that failed or has no valid RESULT
scores 0, so errors count against the arm that made them. In smells, choose
and race are left out (known limit 1: chance alone reaches the ceiling), so
smells uses seven skills, and deeparch and xomo use all nine. No other
skill is left out. The other limits in section 5 (skills at 1.00 in smells,
spot's ceilings in deeparch and xomo, justify's free third) affect every
arm alike. They make SAME more likely, not a wrong direction, and are
reported, not corrected for.

**The reuse test on quality.** The same pairs as section 7: T2 against T1,
T4 against T3, T6 against T5. A pair is *for Timm* if `same` says DIFFERENT
and the reuse arm's mean quality is higher. It is *against Timm* if `same`
says DIFFERENT and the reuse arm's mean is lower.

In one domain:

- **For Timm** if at least two of the three pairs are for Timm and none is
  against.
- **Against Timm** if at least two pairs are against Timm and none is for.
- **Neither** is anything else, including all three SAME.

Overall: for or against Timm if it holds in at least two of the three
domains; otherwise neither.

**One verdict from lines and quality.** The lines verdict decides and
quality can veto it, for either side:

- **Timm wins** if the reuse test on lines (section 7) goes to Timm overall
  and quality is not against Timm overall.
- **The rival wins** if the reuse test on lines goes to the rival overall
  and quality is not for Timm overall.
- **Mixed** is anything else: lines mixed; less code bought with more
  errors (lines for Timm, quality against); or no less code but fewer
  errors (lines for the rival, quality for Timm).

Quality alone cannot give Timm a win: with several skills near ceiling, a
quality verdict of "neither" is the expected outcome and is no evidence
either way. The verdict is given per domain by the same rule, and overall.

**Library test on quality (reported, not counted).** T6 against T2 on
quality is reported per domain beside section 7's library verdict, with the
direction and `same`'s verdict. It does not change that verdict or the one
above.

**T7.** As in section 7, T7's quality is described and is not counted.

## 9. Transfer across domains

**Design (agreed in #2).** Only T7 is tested for transfer. The team builds the
ten skills for smells first, tagged `step1` to `step10` from an empty
`machine/` at `step0`. They then extend the same code to deeparch, tagged
`xfer2`, and then to xomo, tagged `xfer3`. The order, smells, then deeparch,
then xomo, is fixed here before any ladder code exists. It is the order used
everywhere else in the project, so it was not picked to suit the result. It
is also the harder direction: code written for two yes/no goals to maximise
has to stretch to one numeric goal, and then to four, all to minimise. A
transfer is finished when the ladder tests for that domain pass
(`tests/test_ladder.py`: 10 tests at `step10`, 20 at `xfer2`, 30 at
`xfer3`).

**How it was built (added 2026-11-26).** The ladder was written by hand on
a separate branch, `ladder-sandbox`, from 2026-11-19 to 2026-11-25, with a
pull request for each rung, revision and transfer (#61 to #76). Taylor
wrote the starting files and rungs 9 and 10; Greg wrote rungs 1 to 8, the
revisions and both transfers. No LLM wrote ladder code; what an LLM did do
is listed in `docs/AI-DISCLOSURE.md`.

On 2026-11-26 the commits were copied onto `main` unchanged and tagged
there. Each copied commit names its original, and the final `machine/` is
identical to the sandbox's. `ladder-sandbox` and its pull requests are kept
as the record of the order in which the work was done.

Three rungs were revised after they first passed: rung 5 (26 lines, written
while rung 8 was being built), rung 8 (18 lines) and rung 10 (3 lines). A
revision is charged to the rung it revises, so on `main` the rung 5
revision sits directly after rung 5. We chose this rule on 2026-11-26,
after seeing the counts under both rules: it moves 26 lines from rung 8 to
rung 5 and leaves the total unchanged.

Between rungs we ran the harness's 0-to-1 scores on the ladder and saw
them. The model-written treatments saw no score. The client measures
(section 10) were written on 2026-11-24, after rungs 1 to 8 and their
revisions. Rungs 9 and 10, the rung 10 revision and the spot method for
deeparch and xomo were written after that date.

**What is counted.** New lines under the same rule as every other
treatment (settled decision 7): raw added lines from `git diff --numstat`
under `machine/`, between tags. Three numbers:

- *Build*, smells: `step0` to `step10`, the sum of the ten per-step counts.
- *Transfer 2*, deeparch: `step10` to `xfer2`.
- *Transfer 3*, xomo: `xfer2` to `xfer3`.

All new lines count, including any settings specific to a domain. The report gives the three
counts and two ratios: transfer 2 ÷ build, and transfer 3 ÷ build.

**Quality at each tag.** The ladder tests only check that each skill runs
and prints a valid RESULT line, so a transfer could pass them and still
answer badly. The ladder is therefore scored, with the same scoring code as
every other treatment (`harness/t7.py --tag`, ten trials), as it stood at
three tags: at `step10` on smells; at `xfer2` on deeparch, and on smells
again; at `xfer3` on xomo, and on smells and deeparch again. Scoring an
earlier domain again shows whether a later transfer harmed it. The report
gives mean quality per domain at each tag beside the line counts. A
transfer with few new lines and clearly lower quality than the build is
reported as that, in words. No cutoff is set, and quality here changes no
count and no verdict.

**How it is read.** This is one hand-written ladder, so there is one
observation per number and `same` cannot be applied. As with T7 in section
7, the numbers are described and are not counted in any win condition, and
no cutoff is set. The two predictions, stated now:

- *Timm:* the machinery built for smells is reused, so each ratio is well
  below 1, and transfer 3 is no larger than transfer 2, because xomo can
  also reuse what deeparch added.
- *The rival:* each domain is a new problem, so each ratio is near 1: a
  second domain costs about as much as building the first.

**What this cannot show.** We know all three domains while we build
smells. Code written with deeparch and xomo in mind would raise the build
count and lower the transfer counts, which flatters Timm. This is one reason
no verdict is drawn from these numbers. The report states the limit beside
the transfer table (#28).

**The LLM arms.** T1 to T6 get no transfer measure. Each trial is a fresh
ladder on one domain, by design. A cross-domain LLM arm would be a new
treatment and several hundred more calls. The report says that the
evidence for transfer comes from T7 only.

## 10. Added after the trials (2026-11-26)

Three things in the report are not in the sections above. All three were
added after the trials of T1 to T6 had run and their results had been seen.
They describe; they do not decide. No win condition in section 7 or 8 uses
them, and no verdict changes because of them.

**Client measures.** Each skill is also scored in the client's own units,
for example the bill after a fix, or the place of a pick among the rows
(`harness/semantic.py`). The measures and their baselines were chosen on
2026-11-24, after the first results and after rungs 1 to 8 of the ladder;
section 9 says which parts of the ladder came later. The 0-to-1 quality of
section 5 is still the score that sections 7 and 8 use.

**The pass line.** In a trial a treatment wins a skill when it meets that
skill's client test: for most skills, beating a baseline such as rows
picked at random; for fix, meeting the ask's target; for certify and
justify, giving the right verdict. The tests are listed at the top of
`harness/semantic.py`. A treatment passes a skill in a domain
when it wins at least eight trials of ten. The line was ten of ten until
2026-11-26, a value kept from the three-trial stage; we moved it after
seeing the counts at ten, eight and seven. The report gives the counts at
eight and states those at ten and at seven.

**Budget.** $100 for model calls. The reported trials cost $71.78 at list
price (1,800 calls). Practice runs made after cost was first recorded, on
2026-11-15, cost about $12 more. Two pilots and a shakedown before that
date, 2,400 calls, were not metered.
