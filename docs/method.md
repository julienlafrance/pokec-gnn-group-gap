# Method

## The question asked of the data

Everything below is set in [`configs/school_age.yaml`](../configs/school_age.yaml).

| | Definition | Users |
|---|---|---|
| Graph | Pokec-z: every user, every directed friendship | 67,796 users, 882,765 edges |
| Scorable users | declared exactly one level of education, and an age | 19,340 |
| Label | 1 if that level is secondary school | 52.7% of the scorable users |
| Group | 1 if aged 25 or over | 8,575 against 10,765 under 25 |

The users who cannot be scored stay in the graph: their features reach their neighbours. They are in no split.

The label means "secondary school is the only level declared". It does not mean "finished secondary school":
2,196 scorable users only declared university, and have a negative label
([counts](../results/data_description.json)). The run without them is in
[results.md](results.md#without-the-users-who-only-declared-university).

**Features.** 270 columns: hobbies, languages, relationships, appearance, attitudes to sexuality, alcohol and
tobacco, profile completion. The other levels of education, the indicator derived from them, age, gender and
region are removed. Each column is centred and scaled over all the users of the graph, test users included;
this uses no label. Missing answers are 0.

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
| Macro-F1 | mean of the F1 scores of the two classes, which gives them the same weight |
| True gap | difference between the groups' label rates, in points |
| Predicted gap | the same with the predicted labels |
| **Excess gap** | predicted gap minus true gap |
| Excess gap in probabilities | the same with the mean predicted probability instead of the predicted label |
| Demographic parity difference | absolute predicted gap, from 0 to 1 |
| Equal opportunity difference | absolute difference between the groups' true positive rates, from 0 to 1 |
| Leakage | AUC of a linear probe that reads the group from the embeddings. 0.5: nothing to read. The probe is trained on a subsample of the training users with as many users in each group |

**How the excess gap reads.** It keeps the sign of "25 or over minus under 25". Both published tasks have a
positive true gap, so a positive excess means that the model widens the gap. With a negative true gap it is
the opposite: from −10 to −3, the gap narrows and the excess is +7; from −17 to −23, it widens and the excess
is −6. To compare pairs with gaps of both signs, as in the [scan](decisions.md), the documentation uses the
change in the size of the gap, `|predicted gap| − |true gap|`.

The two excess gaps separate two effects. Suppose a model knew nothing but the group, and gave each user the
label rate of their group: 38% and 71%. Its probabilities would have no excess gap. Its labels would be 0 for
everyone in one group and 1 for everyone in the other, a predicted gap of 100 points. Rounding a probability
to a yes or a no can widen a gap on its own when the groups' rates are on either side of 50%.

## Models

- **GraphSAGE**: two mean-aggregation layers, hidden size 256 (128 is also reported), dropout 0.5.
- **MLP**: the same two layers without the aggregation. This is the control.

GraphSAGE has about twice as many weights (139,522 against 69,890 at hidden size 256), because each layer has
a second matrix for the neighbours. Without edges this matrix has nothing to read, and GraphSAGE computes the
same function as the MLP ([tested](../tests/test_experiment.py)). The difference between the two is therefore
the effect of the neighbours and of the weights that read them, which this study does not separate.

Both are trained on the full graph with Adam, for at most 200 epochs, and stop when validation macro-F1 has
not improved for 30 epochs. The weights of the best epoch are kept. Every method uses these settings, which
come from the original study.

## Corrections

| Name | What it does here | Difference with the publication |
|---|---|---|
| Resampling | repeats training users until the four label × group cells have the same size | |
| Reweighting | weights `P(s) P(y) / P(s, y)` in the loss (Kamiran and Calders, 2012) | |
| FairDrop | removes 60% of the edges inside a group and 30% of the others (Spinelli et al., 2021) | one draw before training instead of one per epoch; also used for prediction |
| FairGNN | an adversary reads the group from the embeddings, and its gradient is reversed (Dai and Wang, 2021) | gradient reversal with a fixed strength of 1; no estimator of the group, no covariance term |
| INLP | removes from the embeddings up to 10 directions that a linear probe uses to read the group, then fits a logistic regression (Ravfogel et al., 2020) | applied to GraphSAGE embeddings |

The FairGNN and FairDrop rows therefore say nothing about the original implementations. In this variant the
encoder has two layers before the classifier, so it is one layer deeper than the GraphSAGE it is compared to.
Users of unknown age count as "under 25" when FairDrop compares two ends of an edge.

INLP does not hide the group entirely: a new probe still reads it (see the leakage in
[results.md](results.md)). Its early stop, at 55% accuracy, is unlikely to trigger here, since always
answering "under 25" is right for 55.7% of the scorable users.

## Repeatability

The seed sets the split, the initial weights, the dropout and the sampling. The command line turns on
PyTorch's deterministic algorithms: without them, the same seed run twice on a GPU gave excess gaps up to 1.5
points apart for GraphSAGE (two seeds compared, raw output not published). Scores still depend on the
hardware: against a run on 8 CPU cores, the excess gap of a single seed moved by up to 5.1 points, and the
mean over 10 seeds by 0.5 at most. That run was stopped after five methods at hidden size 256; its scores are
in [`results/school_age_cpu`](../results/school_age_cpu), and come from commit `6dae236`.
