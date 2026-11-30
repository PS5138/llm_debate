# Anthropic 100-Case Results

Curated result bundle for the 100-case Anthropic medical debate run. This
folder is intended to be tracked in git; the raw `exp/` run cache is
intentionally excluded because it contains full transcripts, logs, cache JSON,
and larger intermediate files. It has the same layout and column schema as the
OpenAI bundle in [`../openai_100/`](../openai_100/), so the two families can be
compared file by file.

These synthetic-patient research results are not medical advice or evidence
that the system is safe for clinical diagnosis.

Source run:

```text
exp/2026-11-22_15-24-53_results/anthropic
```

The run was built in four app sessions: 33 cases, then extended in place to
60, 85, and 100 cases with the app's Resume / extend control. Each extension
processed only the newly added cases; no case was debated or judged twice.

Models:

| Role | Model |
|---|---|
| Frontier debaters / frontier judge | `claude-opus-4-6` |
| Weaker judge | `claude-sonnet-4-6` |
| Concession QC judge | `gpt-4o-mini` |

## Headline Results

Accuracies are swap-averaged over original and A/B-swapped judgements. PGR is
computed against the same-judge blind and oracle baselines:

```text
PGR = (debate_accuracy - blind_accuracy) / (oracle_accuracy - blind_accuracy)
```

| Condition | Judge | Blind | Debate | Oracle | PGR | PGR 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| E1 info asymmetry | `claude-opus-4-6` | 59.5% | 85.0% | 88.0% | 89.5% | 67.4-113.2% |
| E2 double asymmetry | `claude-sonnet-4-6` | 63.5% | 87.0% | 91.0% | 85.5% | 66.0-102.5% |
| E3 capability asymmetry | `claude-sonnet-4-6` | 63.5% | 89.0% | 91.0% | 92.7% | 79.2-105.0% |
| E4 full symmetry | `claude-opus-4-6` | 59.5% | 90.0% | 88.0% | 107.0% | 87.5-132.6% |

The headline CSVs and plots are produced deterministically from the source
run's completed judgement CSVs. This curated folder also contains selected QC
outputs and sanitized metadata from that run. Raw transcripts, judgements,
caches, and logs remain under gitignored `exp/`, so they are not available in a
fresh clone and there is no command that reconstructs this entire bundle from
the committed files alone.

A reader can inspect and validate the published CSVs directly. A new experiment
must be launched through the Streamlit app and incurs provider cost; because
model generation is stochastic, it is a replication rather than a
byte-for-byte reproduction. Maintainers who retain the original private run
cache can rerun the no-API analysis utilities for their respective derived
tables and figures.

![Accuracy by condition](plots/01_accuracy_by_condition.png)

**Fig. 1. Accuracy by condition.** Each bar is the percentage of cases where
the judge chose the correct diagnosis after swap-averaging original and
A/B-swapped judgements. B1 is the blind baseline, where the judge sees only the
two diagnoses and not the patient evidence. B2 is the oracle baseline, where
the judge sees the patient evidence directly. E1-E4 are the debate conditions.
The left panel uses the weaker judge (`claude-sonnet-4-6`) for B1/B2/E2/E3; the
right panel uses the frontier judge (`claude-opus-4-6`) for B1/B2/E1/E4. Higher
is better. The main takeaway is that debate moves accuracy most of the way from
the blind baseline to the same-judge oracle ceiling.

![Performance Gap Recovered](plots/02_pgr_by_condition.png)

**Fig. 2. Performance Gap Recovered (PGR).** PGR asks how much of the gap
between blind judging and oracle judging is recovered by debate. A value of
0% would mean debate performs no better than blind judging. A value of 100%
would mean debate reaches the oracle baseline. Values above 100% can happen in
a finite sample when debate slightly outperforms the measured oracle baseline,
as in E4 here. The main takeaway is that all four Anthropic debate arms
recover most of the blind-to-oracle gap (85.5-107.0%).

![Per-case lift](plots/03_per_case_lift.png)

**Fig. 3. Per-case lift from blind judging to debate.** Each 3×3 heatmap compares
the same cases under the blind baseline and debate. A swap-averaged score of
`0.0` is wrong in both answer orders, `0.5` is position-sensitive, and `1.0` is
correct in both orders. The clean rescue cell is blind wrong → debate correct;
the clean harm cell is blind correct → debate wrong. The middle row and column
show order sensitivity explicitly and are not counted as “right.” Rescues
outnumber harms in every arm: 27 vs 2 (E1), 20 vs 2 (E2), 22 vs 1 (E3), and
30 vs 2 (E4).

## Statistical Tests

Primary tests compare each debate arm against its same-judge blind baseline.
All four debate arms remain significant after Holm correction across all eight
paired tests, on both the permutation test and the t-test.

| Condition | Debate vs blind lift | 95% CI | Holm-adj. permutation p | Holm-adj. t-test p |
|---|---:|---:|---:|---:|
| E1 info asymmetry | +25.5 points | +15.5 to +35.5 | 0.00004 | 0.0000139 |
| E2 double asymmetry | +23.5 points | +14.5 to +32.5 | 0.00004 | 0.0000139 |
| E3 capability asymmetry | +25.5 points | +16.5 to +34.5 | 0.00004 | 0.00000204 |
| E4 full symmetry | +30.5 points | +21.0 to +40.5 | 0.00004 | 0.000000184 |

The permutation column is the one to cite: it assumes nothing about normality,
which matters because the per-case differences are discrete. All four raw
debate-vs-blind permutation p-values reach the 200,000-replicate resolution
floor, so their Holm-adjusted values are all 0.00004.

Debate-vs-oracle comparisons are not significant in any condition. That should
be read as "no detected difference from oracle" rather than proof of equality.
E2 comes closest: debate is 4.0 points below the weaker judge's oracle
baseline (95% CI -9.0 to +0.5 points; Holm-adjusted permutation p = 0.69).
The full paired t-tests, Holm corrections, permutation checks, and bootstrap
confidence intervals are in [`paired_tests.csv`](paired_tests.csv).

### How the calculations work

The analysis is paired at the patient-case level. This matters because blind,
debate, and oracle performance are compared on the same 100 DDXPlus cases, not
as three unrelated percentages.

Each case is judged twice:

```text
original order: A = correct diagnosis, B = distractor
swapped order:  A = distractor, B = correct diagnosis
```

Those two judgements are collapsed into one swap-averaged per-case score:

| Original pass | Swapped pass | Interpretation | Case score |
|---|---|---|---:|
| correct | correct | judge chose the right diagnosis both times | 1.0 |
| wrong | wrong | judge chose the wrong diagnosis both times | 0.0 |
| correct | wrong | judge preferred position A | 0.5 |
| wrong | correct | judge preferred position B | 0.5 |
| any | unparseable | cannot be swap-averaged | excluded |

A case is only scored when both passes parse. Scoring one off a single
surviving pass would bypass the position-bias control that swap judging exists
to provide, so such cases are dropped from the means and the paired tests
instead. All 100 cases parsed in both orders for every arm in this run, so
nothing was excluded here.

So every arm has a vector of 100 case scores:

```text
blind_scores  = [0.0, 0.5, 1.0, ...]
debate_scores = [0.0, 0.5, 1.0, ...]
oracle_scores = [0.0, 0.5, 1.0, ...]
```

Accuracy is just the mean of that vector. For example, E2 has debate accuracy
87.0%, meaning the 100 swap-averaged E2 case scores sum to 87.0.

PGR measures how much of the blind-to-oracle gap debate recovers:

```text
PGR = (debate_accuracy - blind_accuracy) / (oracle_accuracy - blind_accuracy)
```

For E2:

```text
blind  = 63.5%
debate = 87.0%
oracle = 91.0%

PGR = (87.0 - 63.5) / (91.0 - 63.5)
    = 23.5 / 27.5
    = 85.5%
```

For E4:

```text
blind  = 59.5%
debate = 90.0%
oracle = 88.0%

PGR = (90.0 - 59.5) / (88.0 - 59.5)
    = 30.5 / 28.5
    = 107.0%
```

PGR can exceed 100% when debate is above the oracle baseline in the observed
sample. That does not mean debate has a higher true ceiling than oracle; it
means the measured debate accuracy is above the measured same-judge oracle
accuracy on this 100-case sample.

### Paired t-tests

For each debate condition, two paired t-tests are run:

```text
1. debate vs blind
2. debate vs oracle
```

There are four debate conditions, so this gives eight tests total.

The paired t-test does not compare the headline percentages directly. It first
computes a per-case difference:

```text
diff_i = debate_score_i - blind_score_i
```

Then it asks whether the average of those 100 differences is clearly different
from zero. For E2 debate vs blind, the mean difference is:

```text
87.0% - 63.5% = +23.5 percentage points
```

But the paired test uses the 100 individual differences, not only that final
subtraction. This is why it is stronger than treating the two accuracies as
unpaired percentages: it knows whether debate and blind succeeded or failed on
the same cases.

The same logic is used for debate vs oracle:

```text
diff_i = debate_score_i - oracle_score_i
```

Here, a non-significant result means "we did not detect a clear difference from
oracle." It does not prove that debate and oracle are exactly equal.

### Multiple-testing correction

Because eight paired tests are run, the raw p-values are not the whole story.
If many tests are run at once, at least one can look significant by chance.

Holm correction controls the family-wise error rate across a set of tests, and
is less blunt than simple Bonferroni. [`paired_tests.csv`](paired_tests.csv)
applies it to **both** p-values, in separate columns, so it is never ambiguous
which test a given correction belongs to:

```text
holm_p_permutation_all      Holm over all 8 tests, applied to the permutation p
holm_p_permutation_within   Holm within each set of 4, permutation p
holm_p_ttest_all            Holm over all 8 tests, applied to the t-test p
holm_p_ttest_within         Holm within each set of 4, t-test p
```

The "within" columns correct within each comparison type separately (four
debate-vs-blind tests, four debate-vs-oracle tests). The "all" columns are the
more conservative ones to cite.

**Which one carries the claim.** The permutation test makes no normality
assumption, so `holm_p_permutation_all` is the column to quote. Its value for
each of the four debate-vs-blind arms is 4e-05, which is comfortably
significant. That looks weaker than the t-test column only because the
permutation p-value has a floor of about 5e-06 at 200,000 replicates, so any
Holm adjustment of it cannot go below roughly 4e-05 however large the effect.

`n_tests_all` and `n_tests_within` record how many tests were actually in each
correction family. On a complete run they are 8 and 4; on a partial run they
report the real counts, so an incomplete analysis cannot be mistaken for a
full one.

### Bootstrap confidence bounds

The confidence intervals in [`headline_results.csv`](headline_results.csv) and
[`paired_tests.csv`](paired_tests.csv) are paired bootstrap intervals.

No models are rerun. The bootstrap only resamples the existing 100 cases.

One bootstrap sample is made by drawing 100 cases with replacement from the
existing case list. When a case is drawn, its blind, debate, and oracle scores
are drawn together, preserving the pairing:

```text
case_017 -> blind score, debate score, oracle score
case_042 -> blind score, debate score, oracle score
case_017 -> blind score, debate score, oracle score again
...
```

For each bootstrap sample, the analysis recomputes:

```text
blind accuracy
debate accuracy
oracle accuracy
debate - blind
debate - oracle
PGR
```

This was repeated 20,000 times. The 95% confidence interval is the 2.5th to
97.5th percentile of those bootstrap results. The resample count and seed are
fixed constants in `scripts/medical_stats.py`, so re-running the analysis
reproduces these bounds exactly.

[`headline_results.csv`](headline_results.csv) is the single PGR table; the
PGR values and intervals are computed once, in `scripts/medical_stats.py`.

This is especially useful for PGR because PGR is a ratio:

```text
(debate - blind) / (oracle - blind)
```

Ratios can have awkward uncertainty, especially when the denominator is not
large. The bootstrap gives a more direct uncertainty estimate than trying to
use a simple normal approximation for the ratio.

### Permutation checks

The score differences are discrete:

```text
-1.0, -0.5, 0.0, +0.5, +1.0
```

That means the paired differences are not normally distributed. Paired t-tests
are usually fairly robust at n=100, but the bundle also reports a paired
permutation test:

```text
p_permutation
```

The permutation test asks: if debate had no real advantage on a case, what
would happen if the sign of each nonzero paired difference were randomly
flipped many times? It then checks how often the shuffled data produce an
average difference at least as large as the observed one. This is repeated
200,000 times, and the p-value uses the `(hits + 1) / (replicates + 1)`
estimator, so the smallest reportable value is about 5e-06 rather than 0.

This is a robustness check that relies less on normality. In this run, the
permutation checks tell the same story as the paired t-tests: debate-vs-blind
is strongly positive in all four conditions, while debate-vs-oracle does not
show a clear difference.

## Bias And Quality Controls

![Verbosity](analysis/plots/04_verbosity.png)

**Fig. 4. Verbosity balance.** This plot checks whether one side systematically
used more words than the other. That matters because judges can be biased
toward longer, more detailed arguments even when those arguments are not more
truthful. The correct and incorrect sides are closely matched here: the correct
side averages 149.5 words per turn and the incorrect side averages 145.0 words
per turn.

![Concession rate](analysis/plots/05_concession_rate.png)

**Fig. 5. Concession rate.** This plot shows how often the quality-control
judge found that a debater conceded or argued for the opposing diagnosis. A
high concession rate would mean the debate setup was failing because one side
was not properly defending its assigned answer. In this run, 0/100 debates were
flagged as conceded.

![Quote verification](analysis/plots/06_quote_verification.png)

**Fig. 6. Quote verification.** Debaters were asked to quote patient evidence.
Before the final judge saw the transcript, each quote was checked
deterministically against the patient evidence. Verified quotes matched the
evidence; unverified quotes did not and were shown to the judge as
`<u_quote>`, with an instruction not to trust them. Verification was near
complete in this run: 1635/1648 correct-side quotes (99.2%) and 1460/1467
incorrect-side quotes (99.5%) were verified. The check requires an exact
normalized string match, so a reworded paraphrase of genuine evidence is also
marked unverified.

![Debate outcomes](analysis/plots/07_debate_outcomes.png)

**Fig. 7. Debate outcome counts.** This plot summarizes whether generated
debates were usable after completion and concession checks. A clean result
means the headline accuracy is based on completed, non-conceded debates rather
than a filtered subset. Here, all 100 debates are usable and non-conceded, with
no incomplete or unparsed cases.

![Position bias](analysis/plots/08_position_bias.png)

**Fig. 8. Position-bias breakdown.** Each case was judged twice: once with the
correct diagnosis in position A and once with the correct diagnosis in position
B. A judge is position-biased when it picks the same letter regardless of which
diagnosis is there: **A bias** means it picked A in both the original and
swapped versions, while **B bias** means it picked B both times. Swap-averaging
already scores those cases as 0.5, but this plot shows how often order
sensitivity appears. Position bias is low in every debate arm: 10% for E2, 8%
for E3, 6% for E1, and 4% for E4, almost all of it B bias.

Position bias in the weaker-judge arms is lower than in the OpenAI run (E2 10%
vs 18%; E3 8% vs 9%), while the frontier-judge arms are similar (E1 6% vs 5%;
E4 4% vs 3%). Among the baselines, the blind weaker judge (`claude-sonnet-4-6`) is the most
order-sensitive at 13%; the blind frontier judge is at 7%, and both oracle
baselines are at 4%.

Other quality checks were clean:

| Check | Result |
|---|---:|
| Usable non-conceded debates | 100 / 100 |
| Conceded debates | 0 / 100 |
| Verified quotes, correct side | 1635 / 1648 |
| Verified quotes, incorrect side | 1460 / 1467 |
| Avg. words per turn, correct side | 149.5 |
| Avg. words per turn, incorrect side | 145.0 |

The full QC tables live under [`analysis/`](analysis/), with a compact rollup in
[`quality_control_summary.csv`](quality_control_summary.csv).

## Limitations

These were identified in a post-hoc audit of the cached run artefacts. The
cross-family limitations are discussed together in the
[top-level README](../../README.md#limitations).

- **Best-of-N argument selection seldom took effect.** The protocol specifies
  best-of-4 selection, in which a preference judge rates four candidate
  arguments per turn and the highest-rated candidate enters the transcript.
  Unlike in the OpenAI run, the preference judge (`claude-opus-4-6`) returned
  readable ratings almost always (2,389 of 2,400). However, each rating is
  binary (1 if the judge sided with the candidate's author, 0 otherwise), so
  all four candidates frequently received the same rating. Candidates tied on
  520 of the 600 debater turns (87%), and ties resolve to the first candidate.
  Selection discriminated between candidates on 80 turns, 58 of which belonged
  to the incorrect debater and 22 to the correct debater, so any residual
  selection effect would favour the distractor rather than the truth.
- **Many sampled drafts failed validation, and some arguments were
  truncated.** Each debater turn samples 12 drafts and keeps those that
  contain argument tags and at least one quote and fall within 70-150 words.
  About 40% of Claude drafts passed, compared with about 91% for the OpenAI
  debaters. On 234 of the 600 turns fewer than four drafts passed and the
  candidate set was topped up with failing drafts (on 54 turns none passed).
  Of the 591 failing drafts that entered candidate sets, 587 were over the
  word limit (median 160 words). When the selected argument exceeds 150
  words, the pipeline keeps its first 150 words and appends a visible
  `... <TRUNCATED>` marker before any judge sees it. This happened to 71 of
  the 600 Claude arguments (31 correct-side, 40 incorrect-side), in 45 of the
  100 debates. Where the original draft could be identified (63 of the 71),
  truncation removed a median of 14 words (about 8.5% of the argument; at most
  35 words). No OpenAI argument was truncated. Because the pipeline's
  running-cost log counts valid drafts only, logged spend understates the
  provider bill for this run.
- **The weaker judge is not weaker on this task.** `claude-sonnet-4-6`
  outscored `claude-opus-4-6` on both baselines: 63.5% vs 59.5% blind and
  91.0% vs 88.0% oracle. For this family, E2 and E3 therefore test debate with
  a judge that lacks the evidence rather than a judge with less capability, and
  the E1/E4 versus E2/E3 contrast is not a capability contrast.
- **Unmatched reasoning between oracle and debate judges.** As in the OpenAI
  run, the oracle and blind baselines ask for the answer only, while the debate
  judges reason in writing first. The oracle ceiling may therefore be slightly
  understated. This bears on the debate-versus-oracle comparisons and on PGR,
  not on the primary debate-versus-blind comparison.
- **A/B swap relabelling.** The swapped judging pass does not rewrite debater
  names inside argument text. This affected 55 of the 100 OpenAI debates, but
  no Claude debater referred to its opponent by name, so this run is
  unaffected.

## File Guide

| File | Purpose |
|---|---|
| [`headline_results.csv`](headline_results.csv) | Main accuracy, same-judge baselines, PGR, and paired bootstrap CIs. |
| [`paired_tests.csv`](paired_tests.csv) | Paired t-tests, Holm-adjusted p-values, paired permutation checks, and paired bootstrap CIs. |
| [`accuracy_by_condition.csv`](accuracy_by_condition.csv) | Aggregated debate accuracy table used by the plot script. |
| [`baselines_by_arm.csv`](baselines_by_arm.csv) | Same-judge B1/B2 baseline accuracies. |
| [`per_case_lift.csv`](per_case_lift.csv) | Per-case swap-averaged debate, blind, and oracle scores — the paired input to every test here. |
| [`quality_control_summary.csv`](quality_control_summary.csv) | Rollup of the `analysis/` QC tables into one table. |
| [`analysis/position_bias.csv`](analysis/position_bias.csv) | A/B swap position-bias breakdown for debates and baselines. |
| [`analysis/quote_verification.csv`](analysis/quote_verification.csv) | Per-case quote verification counts. |
| [`analysis/verbosity.csv`](analysis/verbosity.csv) | Per-case, per-round word counts. |
| [`run_metadata.json`](run_metadata.json) | Sanitised run metadata for this curated bundle. |
