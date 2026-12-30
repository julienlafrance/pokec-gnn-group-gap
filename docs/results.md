# Results

Every number comes from a file of [`results/`](../results), written by `make results` unless stated otherwise.
`runs.csv` has one line per trained model, with the number of epochs, the first and last loss, and the
duration.

The ± are population standard deviations over 10 seeds that split the same users again. They describe the
spread of the procedure, and are not confidence intervals. An empty cell was not measured.

## All methods

Hidden size 256. True gap: 33.1 points.

| Method | Macro-F1 | Excess gap | Excess gap in probabilities | Equal opportunity difference | Leakage |
|---|---|---|---|---|---|
| MLP (no graph) | 0.695 ± 0.008 | +9.2 ± 1.9 | −6.0 ± 1.3 | 0.23 | 0.86 |
| GraphSAGE | 0.735 ± 0.006 | +14.0 ± 2.5 | −0.2 ± 1.9 | 0.19 | 0.89 |
| Resampling | 0.712 ± 0.005 | +2.0 ± 3.1 | −6.3 ± 5.1 | 0.11 |  |
| Reweighting | 0.714 ± 0.005 | +1.6 ± 2.4 | −8.1 ± 4.0 | 0.10 |  |
| FairDrop | 0.722 ± 0.006 | +13.0 ± 1.3 | −2.5 ± 1.9 | 0.20 |  |
| FairGNN variant | 0.726 ± 0.009 | +15.1 ± 1.9 | −7.1 ± 2.6 | 0.19 |  |
| INLP | 0.686 ± 0.014 | −1.2 ± 3.4 | −8.3 ± 2.8 | 0.12 | 0.79 |

Hidden size 128:

| Method | Macro-F1 | Excess gap | Excess gap in probabilities | Equal opportunity difference | Leakage |
|---|---|---|---|---|---|
| MLP (no graph) | 0.697 ± 0.008 | +8.7 ± 1.5 | −5.8 ± 0.7 | 0.22 | 0.86 |
| GraphSAGE | 0.735 ± 0.006 | +15.3 ± 2.0 | +0.5 ± 1.0 | 0.20 | 0.89 |
| Resampling | 0.709 ± 0.007 | −0.1 ± 1.6 | −7.9 ± 3.4 | 0.09 |  |
| Reweighting | 0.714 ± 0.006 | −0.3 ± 2.6 | −9.5 ± 3.3 | 0.07 |  |
| FairDrop | 0.724 ± 0.006 | +12.9 ± 1.8 | −2.0 ± 1.0 | 0.20 |  |
| FairGNN variant | 0.721 ± 0.009 | +17.0 ± 3.5 | −11.9 ± 3.0 | 0.22 |  |
| INLP | 0.661 ± 0.018 | −12.0 ± 5.4 | −18.7 ± 4.1 | 0.05 | 0.68 |

- **GraphSAGE against the MLP**, seed by seed: the graph adds 4.9 ± 3.1 points of excess at hidden size 256
  (from +0.2 to +12.4) and 6.6 at 128 (from +1.8 to +8.8). It also adds 3.9 points of macro-F1.
- **Before the threshold**, GraphSAGE has no excess on average: its mean probabilities reproduce the gap in
  the data, and the MLP's fall short of it. The graph adds 5.9 ± 2.4 points there (from +0.3 to +8.6), about
  as much as on the labels, and 6.2 at hidden size 128. The excess itself appears when probabilities become
  labels, for both models.
- **Resampling and reweighting** bring the predicted gap close to that of the data on average, but not on
  every seed: the excess goes from −3.3 to +5.8 and from −1.8 to +6.2. Two effects add up. The gap in
  probabilities shrinks: its excess goes from −0.2 ± 1.9 to −6.3 ± 5.1 and −8.1 ± 4.0. And the threshold adds
  less: 8.3 and 9.7 points, against 14.2 for GraphSAGE.
- **FairDrop** and **this variant of FairGNN** leave most of the excess.
- **INLP** depends on the hidden size and on the seed: from −7.9 to +4.2 at 256, and −12.0 ± 5.4 on average at
  128. It lowers the leakage without removing it: 0.79 and 0.68, against 0.89 and 0.89.

Resampling and reweighting cannot be ranked: their difference is smaller than their spread.

## Without the users who only declared university

[`configs/school_age_no_university.yaml`](../configs/school_age_no_university.yaml), hidden size 256. The
17,226 scorable users declared exactly one of primary school, apprenticeship and secondary school. Compared
with the first task, the 2,196 who only declared university leave, and 82 who declared university and one
other level come in. Label rates: 39% under 25 and 91% from 25. True gap: 51.8 points.

| Method | Macro-F1 | Excess gap | Excess gap in probabilities | Equal opportunity difference | Leakage |
|---|---|---|---|---|---|
| MLP (no graph) | 0.763 ± 0.006 | −5.9 ± 1.4 | −15.8 ± 1.1 | 0.20 | 0.87 |
| GraphSAGE | 0.821 ± 0.006 | +0.8 ± 0.7 | −6.8 ± 1.0 | 0.18 | 0.90 |
| Resampling | 0.799 ± 0.007 | −3.5 ± 1.2 | −7.2 ± 1.7 | 0.16 |  |
| Reweighting | 0.797 ± 0.008 | −5.3 ± 1.7 | −8.4 ± 2.3 | 0.14 |  |

Same models, same features, same graph; only the scorable users change. GraphSAGE goes from an excess of +14.0
± 2.5 to +0.8 ± 0.7, and the MLP from +9.2 ± 1.9 to −5.9 ± 1.4. The graph still adds 6.7 points (from +5.0 to
+8.6), and 9.0 in probabilities. Why the excess goes away was not measured. The two tasks also differ in the
size of the true gap and in the label rates, so their excess gaps are not on the same footing: with 91% of
positives from 25, little room is left above.

## Behaviour under changed inputs

Trained models, hidden size 256, given modified inputs for prediction only
([`perturbations.csv`](../results/school_age/perturbations.csv)).

| Change | GraphSAGE macro-F1 | GraphSAGE excess gap | Reweighting macro-F1 | Reweighting excess gap |
|---|---|---|---|---|
| None | 0.735 | +14.0 ± 2.5 | 0.714 | +1.6 ± 2.4 |
| Gaussian noise on the features, σ = 0.1 | 0.734 | +13.9 ± 2.7 | 0.713 | +1.5 ± 2.4 |
| Gaussian noise on the features, σ = 0.3 | 0.731 | +13.8 ± 2.6 | 0.710 | +1.1 ± 2.4 |
| Gaussian noise on the features, σ = 0.5 | 0.727 | +12.8 ± 2.8 | 0.702 | −0.2 ± 2.7 |
| 10% of the edges removed | 0.733 | +13.6 ± 2.3 | 0.711 | +1.0 ± 2.5 |
| 30% of the edges removed | 0.730 | +12.6 ± 2.1 | 0.707 | −0.4 ± 2.5 |
| 50% of the edges removed | 0.725 | +10.8 ± 2.1 | 0.699 | −2.2 ± 2.6 |
| 100% of the edges removed | 0.669 | +4.7 ± 2.5 | 0.629 | −6.0 ± 1.8 |

Removing every edge from a trained GraphSAGE is not the same as training without them: the MLP is the control
for that.

## Which features the model uses

Each feature is shuffled among all users, 5 times for each seed, and the loss of macro-F1 is averaged
([`importance.csv`](../results/school_age/importance.csv), hidden size 256).

| Feature | Meaning | Loss of macro-F1 | Correlation with the group |
|---|---|---|---|
| `anglicky` | English | 0.0060 ± 0.0026 | −0.30 |
| `pri chodzi` | while walking | 0.0032 ± 0.0023 | −0.24 |
| `rap` | rap (music) | 0.0022 ± 0.0011 | −0.18 |
| `pc hry` | computer games | 0.0021 ± 0.0013 | −0.20 |
| `zenaty (vydata)` | married | 0.0020 ± 0.0008 | +0.19 |
| `v aute` | in the car | 0.0020 ± 0.0009 | +0.03 |
| `v praci` | at work | 0.0019 ± 0.0010 | +0.07 |
| `chuda` | thin | 0.0018 ± 0.0012 | −0.17 |

The largest loss is 0.0060, for a macro-F1 of 0.735: no single feature carries the prediction. The ranking is
unstable, as the standard deviations are of the same order as the losses. Permutation also underrates features
that are correlated with others.

## The demo experiment

[`configs/demo.yaml`](../configs/demo.yaml) keeps the 19,340 scorable users and the 104,481 edges between
them. `make demo` runs 3 seeds. The table below uses 10 seeds, on 8 CPU cores
([`results/demo`](../results/demo)):

```bash
uv run --no-sync pokec-fairness run configs/demo.yaml --seeds 3 7 13 21 31 42 53 71 89 99 --output results/demo
```

| Method | Macro-F1 | Excess gap | Excess gap in probabilities | Equal opportunity difference | Leakage |
|---|---|---|---|---|---|
| MLP (no graph) | 0.695 ± 0.008 | +9.3 ± 1.3 | −6.6 ± 1.4 | 0.23 | 0.86 |
| GraphSAGE | 0.727 ± 0.007 | +12.1 ± 1.6 | −1.0 ± 1.8 | 0.19 | 0.88 |
| Reweighting | 0.709 ± 0.007 | −0.6 ± 1.9 | −9.1 ± 3.8 | 0.09 |  |

GraphSAGE has a positive excess on 10 of 10 seeds. Its lead over the MLP is 2.8 points on average and is
negative on 1 of the 10 seeds: this smaller graph is not suited to measuring the share of the graph.
