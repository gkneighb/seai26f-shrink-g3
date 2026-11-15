# Requirements

Three clients, three MOOT datasets, one shared codebase. Twenty asks per domain in the client's words, each tagged with the skill it demos. Asks 1–10 are the ladder, one per skill in order, and are the lines given to every treatment. Asks 11–20 are the second lap.

Skills: remember, guess, certify, flow, blame, justify, choose, fix, spot, race.

---

## 1. Smells: the tech lead reviewing code

**Client.** Leads a Java team and reviews pull requests. Every method is described by 46 metrics (length, complexity, nesting depth, use of other classes' data, outside calls, counts of attributes and methods). Two labels say whether a method is a *long method* or has *feature envy*. Finding the smelly ones is the point.

**Data.** `data/smells.csv`, from MOOT `misc/multiLabel.csv`: 445 methods, 46 metrics, goals `Is_LM+`, `Is_FE+`. The file marks both labels as "maximise", so the "best" rows are the smelliest.

| # | The client asks | Skill |
|---|---|---|
| 1 | "Which methods in this codebase are the smelliest? I want to look at those first." | remember |
| 2 | "A new method just landed in a PR. Before I read it, guess whether it's a long method, has feature envy, or both." | guess |
| 3 | "Our senior dev says anything over 50 lines is a smell. Is the data with him?" | certify |
| 4 | "PRs come in all day. Flag the worst offenders as they arrive." | flow |
| 5 | "What makes the smelly methods smelly? Which metrics?" | blame |
| 6 | "Explain to the author why this method got flagged, in terms they can act on." | justify |
| 7 | "I have time to deep-review twelve methods this sprint. Which twelve, so the worst offender is among them?" | choose |
| 8 | "This method's flagged. What's the smallest change that would un-flag it?" | fix |
| 9 | "Which methods look nothing like the rest of the codebase? Generated code, maybe?" | spot |
| 10 | "How do your twelve compare with twelve methods picked at random, and with the worst offender in the whole codebase?" | race |
| 11 | "Is feature envy just long method under another name here, or do they catch different code?" | certify |
| 12 | "Which metrics are noise for us? I don't want to track forty-six things." | blame |
| 13 | "If this method doubled in length and nothing else changed, would you still call it clean?" | guess |
| 14 | "Rank the methods on feature envy alone, and tell me how many of the top ones are also long." | remember |
| 15 | "Is nesting depth or the number of outside calls the better early warning of a smell?" | certify |
| 16 | "These two methods are both flagged. Tell me which to fix first and why, in words I can put in the ticket." | justify |
| 17 | "This method has both smells. What's the least we can change to clear at least one of them?" | fix |
| 18 | "Warn me when a new method is worse than anything we already have." | flow |
| 19 | "Some methods run past 50 lines and still aren't flagged. Which ones, and what do they have in common?" | spot |
| 20 | "Among the short methods, under 50 lines, find me the worst one without reviewing them all." | choose |

**Notes from the data.** 162 long-method, 140 feature-envy, 100 both. 90% of methods of 50+ lines are flagged long-method and none of the shorter ones are, so ask 3 has an easy answer. 18 long methods are not flagged (ask 19). Fix (8, 17) moves away from the file's goal direction.

---

## 2. Deeparch: the ML engineer paying a GPU bill

**Client.** Trains convolutional networks on rented cloud GPUs and pays for the time. Twelve knobs, each with two settings (lower or higher): batch size; the number and the size of filters in each of three layers; and five optimizer settings (learning rate, two betas, epsilon, decay). The goal is the bill, lower is better.

**Data.** `data/deeparch.csv`, a fixed 1,000-row sample (seed 20261113) of MOOT `systems/deeparch.csv`, which holds all 4,096 combinations of the twelve knobs. Goal `Aws-theano-`, read here as the training bill; the file gives no units.

| # | The client asks | Skill |
|---|---|---|
| 1 | "Which of our past training configs were unusually cheap?" | remember |
| 2 | "Guess the bill for this config before I hit launch." | guess |
| 3 | "Everyone says batch size drives the bill. Does the data agree?" | certify |
| 4 | "Configs get queued all night. Flag the ones likely to be cheap as they come in." | flow |
| 5 | "Why are the expensive runs expensive? Which knobs?" | blame |
| 6 | "Justify to finance why we're launching this config and not that one." | justify |
| 7 | "I have budget for twelve training runs this week. Which twelve, so the cheapest setup is among them?" | choose |
| 8 | "This config costs more than our typical run. What's the smallest knob change that gets it under?" | fix |
| 9 | "Some runs have a bill that doesn't fit their settings. Which ones?" | spot |
| 10 | "Compare your twelve against twelve random configs, and against the cheapest config we've ever seen." | race |
| 11 | "Does the learning rate affect the bill at all?" | certify |
| 12 | "Which knobs don't touch the bill? I want to stop tuning them for cost." | blame |
| 13 | "If I switch every layer to the larger filter count, what does the bill do?" | guess |
| 14 | "Show me the cheapest configs that keep the larger filter count in the second layer." | remember |
| 15 | "Is filter size or filter count the bigger cost driver?" | certify |
| 16 | "Explain to a new hire, in plain terms, why this cheap config is cheap." | justify |
| 17 | "I need the larger filter count in every layer. Find the cheapest config that has it, without running them all." | choose |
| 18 | "Flag a new config that will probably cost more than our typical run, before it launches." | flow |
| 19 | "Which runs came in suspiciously cheap for their settings? I want to re-run those." | spot |
| 20 | "Starting from our most expensive config, which single change saves the most?" | fix |

**Notes from the data.** Figures are for the 1,000-row sample, with the full file in brackets. The second layer's filter count changes the mean bill about 2.6 times (2.5), the first 2.0 (1.95), the third 1.55 (1.6); filter sizes 1.1 to 1.4 times (1.04 to 1.34); batch size 8% (5%). In the full file the five optimizer knobs change nothing; in the sample they appear to move the bill by up to 9%, because the sample is not perfectly balanced. So in the sample batch size looks no stronger than an optimizer knob: the honest answer to asks 3, 11 and 12 is that none of these six matters, and a small apparent effect is sampling noise. The median bill is 46.75. Every combination appears once in the full file, so no configuration is unusual in its settings: spot (9, 19) is about bills that don't fit.

---

## 3. Xomo: the project manager planning a build

**Client.** Manages the build of flight guidance software for a spaceplane, working with an assistant manager. The team has sketched thousands of ways the project could be run: how experienced the staff are, how tight the schedule is, how much testing is done, how big the code will be. Each plan has four predicted outcomes, all wanted low: effort, calendar months, defects, risk.

**Data.** `data/xomo.csv`, a fixed 1,000-row sample (seed 20261113) of MOOT `process/xomo_osp2.csv`: 10,000 simulated plans from the XOMO model of NASA's Orbital Space Plane guidance system. 18 rated project factors vary, plus size. Goals `EFFORT-`, `MONTHS-`, `DEFECTS-`, `RISKS-`. File used as shipped.

| # | The client asks | Skill |
|---|---|---|
| 1 | "Of all the ways we could run this project, which plans look unusually good on effort, schedule, defects and risk together?" | remember |
| 2 | "Here's a plan nobody has costed yet. Guess its effort, months, defects and risk before I send it to the estimators." | guess |
| 3 | "My assistant manager swears a relaxed schedule is always the safer bet. Do the plans in the more relaxed half really carry less risk, or is that folklore?" | certify |
| 4 | "New plans come in from the proposal team all week. As each one lands, tell me whether it looks like one of the best." | flow |
| 5 | "When a plan turns out badly on effort, schedule, defects or risk, what do the bad ones have in common?" | blame |
| 6 | "I'm backing plan A over plan B. Give me the reasons in words the review board will accept." | justify |
| 7 | "A full cost review is expensive. I can send twelve plans for review. Which twelve, so the best one is among them?" | choose |
| 8 | "This plan is in the riskiest quarter. What's the smallest change that gets it out?" | fix |
| 9 | "Some plans have numbers that don't fit what the plan is. Which ones look off?" | spot |
| 10 | "Before I trust your twelve, show me how they do against twelve picked at random and against the best plan in the whole set." | race |
| 11 | "Does more testing really cut our defects, or is that wishful thinking?" | certify |
| 12 | "Which of these factors can we stop arguing about, because they barely move any of the four outcomes?" | blame |
| 13 | "We're stuck at 120 thousand lines. Given that size, what else can I change to claw back the schedule?" | fix |
| 14 | "The customer wants it sooner. Tell them, in their terms, what that does to risk and defects." | justify |
| 15 | "If our experienced language people leave and we backfill with newcomers, what happens to the estimates?" | guess |
| 16 | "Show me the plans that are best on defects alone, and what they cost us on the other three." | remember |
| 17 | "Among the plans with the tightest schedule, find me the least bad one without reviewing them all." | choose |
| 18 | "Warn me the moment a new plan would be the riskiest we've seen." | flow |
| 19 | "Which plans have outcomes that don't fit their settings, and which outcome is the odd one?" | spot |
| 20 | "My assistant manager's rule of thumb is: most relaxed schedule, most testing. Do the plans you pick beat that rule?" | race |

**Glossary.** MOOT does not define the columns. The names below follow COCOMO II, except for the defect-removal factors, which come from COQUALMO, one of the models XOMO combines. Checked against the data: 18 rated factors and size vary, and five factors are constant. KLOC size in thousands of lines; SCED required schedule (higher = more relaxed, confirmed by the data); ACAP analyst capability; AEXP application experience (APEX in COCOMO II); LTEx language and tool experience; PCON personnel continuity; TEAM team cohesion; PMAT process maturity; PREC precedentedness, familiarity with this kind of project; FLEx development flexibility; RESL architecture and risk resolution; TOOL use of software tools; CPLx product complexity; ETAT execution testing and tools (COQUALMO); DATA database size; DOCU documentation matched to life-cycle needs; RUSE required reusability; TIME execution-time constraint; STOR main-storage constraint. Constant here: PCAP programmer capability, PLEx platform experience, PVOL platform volatility, RELY required reliability, SITE multisite development. Ignored by the harness (see the notes): AAX automated analysis and PRX peer reviews, COQUALMO's other two defect-removal factors; BX, not defined in MOOT or COCOMO II, so its meaning is unverified.

**Notes from the data.** Correlations are for the full 10,000-row file; the 1,000-row sample is within 0.02. A more relaxed schedule means more months (+0.48) and much less risk (−0.78). Size drives effort, months and defects. Testing cuts defects (−0.39). Team cohesion and complexity barely matter. `AAX`, `BX` and `PRX` are ignored because their names end in a capital X, which marks a column to skip; the file is left as shipped and this is reported. `AAX` and `PRX` are strong predictors of defects (−0.33, −0.49); `BX` moves no outcome by more than 0.03. Plans are random draws spread evenly over the ranges, so spot (9, 19) is about outcomes that don't fit.

---

## How the asks are run (settings, not client words)

These fix what "this one", "typical" and "twelve" mean, so every treatment and every demo uses the same thing.

| Setting | Value |
|---|---|
| Label budget for choose and race | Twelve, in all three domains |
| "A plan/config/method nobody has seen" (guess) | Rows whose goals the harness hides, fixed per trial |
| "This one" (fix) | The worst-ranked row. In smells, the smelliest, and fix moves it toward clean. |
| "A over B", "this and not that", "these two" (justify) | A = the best-ranked row; B = the middle-ranked row. Ask 16 in smells: the two worst-ranked. |
| "This method got flagged" (smells 6) | A = a method with both flags; B = a method with neither, for contrast |
| Ties | Smells has only three rank levels (both flags, one, none). Tied rows share a rank; when one row is needed from a tied group it is drawn at random with the trial's seed |
| "Typical run" (deeparch 8, 18) | The median bill |
| "Riskiest quarter" (xomo 8) | The top 25% on risk |
| "More relaxed half", "tightest schedule" (xomo 3, 17) | Above the median on schedule; the lowest quarter on schedule |
| "Over 50 lines", "under 50 lines" (smells 3, 19, 20) | The method length metric, 50 |
| "Larger filter count" (deeparch 13, 14, 17) | The higher of the two settings |
| "Worst offenders", "likely to be cheap", "one of the best" (flow, ask 4) | The best-ranked quarter of all rows, judged before the row's outcomes are seen |
| Spot, when scored | The harness plants a few altered rows: odd settings in smells; outcomes that don't fit the settings in deeparch and xomo |
