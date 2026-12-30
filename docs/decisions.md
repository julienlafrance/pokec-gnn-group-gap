# Decisions

## How the label and the groups were chosen

A scan trained one GraphSAGE for each pair of a binary column (183 with 5 % to 95 % of positives) and a group (gender, region, age): 549 trainings of
at most 50 epochs, one seed, with all users scorable.

| Group | Pairs | Median excess | Above +1 point | Below −1 point |
|---|---|---|---|---|
| Gender | 183 | −0.1 | 37 | 37 |
| Region | 183 | −0.2 | 8 | 25 |
| 25 or over | 183 | 0.0 | 36 | 38 |
| All | 549 | −0.1 | 81 | 100 |

Secondary school × age had the second largest excess (+7.4 points). The eight best pairs that passed a filter on macro-F1 were run
again on 5 seeds. Four kept an excess of more than twice their standard deviation, among them this one (+6.1 ± 0.9). The published
experiment also restricts the scorable users to those who declared one level of education and their age.

The scan used the same users as the published experiment, so its excess is a selected maximum. The other three pairs
are not studied here. The scan and the 5-seed check belong to the original study: they are not re-run, and the scan's saved scores are in
[`results/pair_scan.csv`](../results/pair_scan.csv).

## Two earlier experiments, not re-run

- **Smoking × age.** A first report gave an excess of +3.6 points for GraphSAGE and +0.6 after reweighting. A notebook run
  later, with other data, filters and features, gave −2.4 ± 1.7 and −8.1 ± 1.6. Several things changed at once, and the cause of
  the reversal was not measured.
- **Sexual attitudes × age.** Not published here: the subject is too sensitive for data about real people. The original study
  reported an excess for GraphSAGE; it was not checked again.

## What changed from the original scripts

The package gives the same test predictions, bit for bit, as the original scripts on the 15 cases compared (same seed, CPU and
library versions). The 8 of them that a later run through the command line covers have the same scores. These changes were then made on purpose:

| Change | Before | After |
|---|---|---|
| Control | none; the excess was attributed to message passing | MLP on the same features and splits |
| Excess before the threshold | not measured | reported for every method |
| GPU runs | the same seed gave different scores | deterministic algorithms, identical scores |
| Dataset | whichever file was found, with the names of Pokec-z and Pokec-n swapped in places | explicit name, checksums and sizes checked |
| Label | described as "finished secondary school"; the filter was said to remove users who only declared university, and kept 2,196 of 2,213 | described as "secondary school is the only level declared"; a second run leaves them out |
| Robustness | one seed; macro-F1 only | ten seeds, with the excess gap, and up to the removal of all edges; INLP left out |
| Correlation of a feature with the group | over all users, unknown ages counted as under 25 | over scorable users |

## Left out

Calibration, per-group thresholds, a tabular foundation model, GNNExplainer and an analysis of language minorities belonged to earlier
questions, and are not needed for this one.
