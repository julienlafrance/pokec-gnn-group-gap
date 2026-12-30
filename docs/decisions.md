# Decisions

## How the label and the groups were chosen

A scan trained one GraphSAGE for each pair of a binary column (183 with 5% to 95% of positives) and a group
(gender, region, age): 549 trainings of at most 50 epochs, one seed, on all 67,796 users. The 20,870 users of
unknown age counted as "under 25".

The true gap is negative in 264 of the 549 pairs, where the signed excess does not tell a widening from a
narrowing ([method.md](method.md#metrics)). This table counts the change in the size of the gap, `|predicted
gap| − |true gap|`:

| Group | Pairs | Median change | Widened by more than 1 point | Narrowed by more than 1 point |
|---|---|---|---|---|
| Gender | 183 | 0.0 | 35 | 27 |
| Region | 183 | −0.1 | 6 | 16 |
| 25 or over | 183 | +0.2 | 48 | 21 |
| All | 549 | 0.0 | 89 | 64 |

In 76 pairs the predicted gap has the opposite sign to the true one, which the size alone does not show.

Secondary school × age has the second largest widening (+7.4 points), and is also second by signed excess,
which is what the original study ranked. That study ran the eight best pairs that passed a filter on macro-F1
again on 5 seeds. Four kept an excess of more than twice their standard deviation, among them this one (+6.1 ±
0.9, raw output not published). Ranking by signed excess left out pairs with a negative gap that widens, and
kept some whose gap narrows. The other pairs are not studied here.

The published experiment also restricts the scorable users to those who declared one level of education and
their age. The scan includes these users, so the excess that led to this pair is a selected maximum. The scan
belongs to the original study and is not re-run; its saved scores are in
[`results/pair_scan.csv`](../results/pair_scan.csv).

## Two earlier experiments, not re-run

- **Smoking × age.** A first report gave an excess of +3.6 points for GraphSAGE and +0.6 after reweighting. A
  notebook run later, with other data, filters and features, gave −2.4 ± 1.7 and −8.1 ± 1.6. Several things
  changed at once, and the cause of the reversal was not measured. The raw output is not published.
- **Sexual attitudes × age.** The dedicated experiment is not in this repository: one experiment was enough to
  ask the question, and this one had the larger reported excess and the less delicate subject. The columns on
  sexuality are not absent, though: they are among the 270 features and the 183 scanned labels, so
  [`importance.csv`](../results/school_age/importance.csv) and [`pair_scan.csv`](../results/pair_scan.csv)
  have lines about them. These lines are aggregates over thousands of users.

## What changed from the original scripts

The package gives the same test predictions, bit for bit, as the original scripts on the 15 cases compared:
six methods on two seeds, and three on one seed at hidden size 128, with the same CPU and library versions
(raw output not published). These changes were then made on purpose:

| Change | Before | After |
|---|---|---|
| Control | none; the excess was attributed to message passing | MLP on the same features and splits |
| Excess before the threshold | not measured | reported for every method |
| GPU runs | the same seed gave different scores | deterministic algorithms, identical scores |
| Dataset | whichever file was found, with the names of Pokec-z and Pokec-n swapped in places | explicit name, checksums and sizes checked |
| Label | described as "finished secondary school"; the filter was said to remove the 2,213 users of known age who declared university without secondary school, and kept 2,196 of them | described as "secondary school is the only level declared"; a second run leaves them out |
| Robustness | one seed; macro-F1 only | ten seeds, with the excess gap, and up to the removal of all edges; INLP left out |
| Correlation of a feature with the group | over all users, unknown ages counted as under 25 | over scorable users |

## Left out

Calibration, per-group thresholds, a tabular foundation model, GNNExplainer and an analysis of language
minorities belonged to earlier questions, and are not needed for this one.
