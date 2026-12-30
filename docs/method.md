# Method

## The question asked of the data

Everything below is set in [`configs/school_age.yaml`](../configs/school_age.yaml).

| | Definition | Users |
|---|---|---|
| Graph | Pokec-z: every user, every directed friendship | 67,796 users, 882,765 edges |
| Scorable users | declared exactly one level of education, and an age | 19,340 |
| Label | 1 if that level is secondary school | 52.7 % of the scorable users |
| Group | 1 if aged 25 or over | 8,575 against 10,765 under 25 |

The users who cannot be scored stay in the graph: their features reach their neighbours. They are in no split.

The label means "secondary school is the only level declared". It does not mean "finished secondary school":
2,196 scorable users only declared university, and have a negative label
([counts](../results/data_description.json)). The run without them is in
[results.md](results.md#without-the-users-who-only-declared-university).

**Features.** 270 columns: hobbies, languages, relationships, profile completion. The other levels of education,
the indicator derived from them, age, gender and region are removed. Each column is centred and scaled over all
the users of the graph, test users included; this uses no label. Missing answers are 0.

| Column | Meaning |
|---|---|
| `zakladne` | primary school |
| `ucnovske` | apprenticeship |
| `stredoskolske` | secondary school |
| `vysokoskolske` | university |

## Metrics

All are computed on the test users, once per trained model. Gaps are "25 or over" minus "under 25".

| Metric | Definition |
|---|---|
| True gap | difference between the groups' label rates, in points |
| Predicted gap | the same with the predicted labels |
| **Excess gap** | predicted gap minus true gap. Positive: the model widens the gap |
| Excess gap in probabilities | the same with the mean predicted probability instead of the predicted label |
| Demographic parity difference | absolute predicted gap, from 0 to 1 |
| Equal opportunity difference | absolute difference between the groups' true positive rates, from 0 to 1 |
| Leakage | AUC of a linear probe that reads the group from the embeddings. 0.5: nothing to read |

The two excess gaps separate two effects. Suppose a model knew nothing but the group, and gave each user the label
rate of their group: 38 % and 71 %. Its probabilities would have no excess gap. Its labels would be 0 for everyone
in one group and 1 for everyone in the other, a predicted gap of 100 points. Rounding a probability to a yes or a no can
widen a gap on its own when the groups' rates are on either side of 50 %.

## Models

- **GraphSAGE**: two mean-aggregation layers, hidden size 256 (128 is also reported), dropout 0.5.
- **MLP**: the same two layers without the aggregation. This is the control.

Both are trained on the full graph with Adam, for at most 200 epochs, and stop when validation macro-F1 has not improved
for 30 epochs. The weights of the best epoch are kept. Every method uses these settings, which come from
the original study.

## Corrections

| Name | What it does here | Difference with the publication |
|---|---|---|
| Resampling | repeats training users until the four label × group cells have the same size | |
| Reweighting | weights `P(s) P(y) / P(s, y)` in the loss (Kamiran and Calders, 2012) | |
| FairDrop | removes 60 % of the edges inside a group and 30 % of the others (Spinelli et al., 2021) | one draw before training instead of one per epoch; also used for prediction |
| FairGNN | an adversary reads the group from the embeddings, and its gradient is reversed (Dai and Wang, 2021) | gradient reversal with a fixed strength of 1; no estimator of the group, no covariance term |
| INLP | projects the group out of the embeddings, then fits a logistic regression (Ravfogel et al., 2020) | applied to GraphSAGE embeddings |

The FairGNN and FairDrop rows therefore say nothing about the original implementations. In this variant the encoder
has two layers before the classifier, so it is one layer deeper than the GraphSAGE it is compared to. Users of unknown
age count as "under 25" when FairDrop compares two ends of an edge.

## Repeatability

The seed sets the split, the initial weights, the dropout and the sampling. The command line turns on PyTorch's
deterministic algorithms: without them, the same seed run twice on a GPU gave excess gaps up to 1.5 points apart
for GraphSAGE (two seeds compared, raw output not published). Scores still depend on the hardware: against a run on 8 CPU cores, the excess gap of
a single seed moved by up to 6.3 points, and the mean over 10 seeds by less than 1. That run was stopped after five methods at
hidden size 256; its scores are in [`results/school_age_cpu`](../results/school_age_cpu).
