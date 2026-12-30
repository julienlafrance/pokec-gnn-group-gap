# Results

Every number comes from a file of [`results/`](../results), written by `make results` unless stated otherwise. `runs.csv` has one line per
trained model, with the number of epochs, the first and last loss, and the duration.

The ± are standard deviations over 10 seeds that split the same users again. They describe the spread of the
procedure, and are not confidence intervals. An empty cell was not measured.

## All methods

Hidden size 256. True gap: 33.1 points.

| Method | Macro-F1 | Excess gap | Excess gap in probabilities | Equal opportunity difference | Leakage |
|---|---|---|---|---|---|
| MLP (no graph) | 0.697 ± 0.006 | +9.0 ± 1.8 | −5.8 ± 1.3 | 0.23 | 0.86 |
| GraphSAGE | 0.733 ± 0.006 | +14.9 ± 1.9 | +0.1 ± 2.1 | 0.20 | 0.89 |
| Resampling | 0.710 ± 0.005 | +0.8 ± 3.1 | −8.5 ± 4.7 | 0.10 |  |
| Reweighting | 0.712 ± 0.007 | +0.7 ± 2.9 | −11.9 ± 3.3 | 0.09 |  |
| FairDrop | 0.724 ± 0.006 | +12.3 ± 1.4 | −1.5 ± 1.1 | 0.20 |  |
| FairGNN variant | 0.717 ± 0.012 | +13.9 ± 4.1 | −9.4 ± 6.7 | 0.17 |  |
| INLP | 0.683 ± 0.023 | −1.9 ± 6.3 | −9.3 ± 5.7 | 0.11 | 0.79 |

Hidden size 128:

| Method | Macro-F1 | Excess gap | Excess gap in probabilities | Equal opportunity difference | Leakage |
|---|---|---|---|---|---|
| MLP (no graph) | 0.698 ± 0.006 | +8.8 ± 1.7 | −5.8 ± 1.3 | 0.21 | 0.86 |
| GraphSAGE | 0.736 ± 0.006 | +15.3 ± 2.2 | +0.1 ± 1.1 | 0.20 | 0.89 |
| Resampling | 0.711 ± 0.005 | +0.4 ± 3.0 | −7.2 ± 5.0 | 0.10 |  |
| Reweighting | 0.714 ± 0.006 | +0.1 ± 2.2 | −10.2 ± 2.5 | 0.08 |  |
| FairDrop | 0.722 ± 0.006 | +13.1 ± 2.5 | −1.7 ± 1.1 | 0.20 |  |
| FairGNN variant | 0.726 ± 0.011 | +18.0 ± 4.7 | −9.3 ± 5.4 | 0.23 |  |
| INLP | 0.660 ± 0.023 | −11.4 ± 7.2 | −18.8 ± 5.2 | 0.07 | 0.69 |

- **GraphSAGE against the MLP**, seed by seed: the graph adds 5.8 points of excess at hidden size 256 (from
  +2.5 to +9.5) and 6.5 at 128 (from +2.5 to +11.1). It also adds 3.6 points of macro-F1.
- **Before the threshold**, GraphSAGE has no excess on average: its mean probabilities reproduce the gap in the data, and the
  MLP's fall short of it. The excess appears when probabilities become labels.
- **Resampling and reweighting** bring the predicted gap to that of the data on average, but not on every seed: from
  −3.8 to +5.3 and from −2.7 to +6.3. They do it by shrinking the gap in probabilities well
  below the true one (−8.5 ± 4.7 and −11.9 ± 3.3 points), which makes up for the threshold.
- **FairDrop** and **this variant of FairGNN** leave most of the excess.
- **INLP** depends on the hidden size and on the seed: from −17.2 to +3.5 at 256, and −11.4 ± 7.2 on average at 128.

Resampling and reweighting cannot be ranked: their difference is smaller than their spread.

## Without the users who only declared university

[`configs/school_age_no_university.yaml`](../configs/school_age_no_university.yaml), hidden size 256. The 17,226 scorable
users declared exactly one of primary school, apprenticeship and secondary school. Compared with the first task, the 2,196 who
only declared university leave, and 82 who declared university and one other level come in. Label rates: 39 % under 25 and
91 % from 25. True gap: 51.8 points.

| Method | Macro-F1 | Excess gap | Excess gap in probabilities | Equal opportunity difference | Leakage |
|---|---|---|---|---|---|
| MLP (no graph) | 0.761 ± 0.007 | −6.6 ± 1.4 | −15.4 ± 1.7 | 0.19 | 0.87 |
| GraphSAGE | 0.822 ± 0.005 | +1.0 ± 1.9 | −7.5 ± 1.5 | 0.18 | 0.90 |
| Resampling | 0.797 ± 0.005 | −4.1 ± 1.1 | −7.0 ± 1.5 | 0.16 |  |
| Reweighting | 0.798 ± 0.007 | −5.3 ± 2.2 | −8.2 ± 2.6 | 0.14 |  |

Same models, same features, same graph; only the scorable users change. GraphSAGE goes from an excess of +14.9 ± 1.9 to
+1.0 ± 1.9, and the MLP from +9.0 ± 1.8 to −6.6 ± 1.4. The graph still adds 7.6 points (from +4.6 to +11.6).
Why the excess goes away was not measured. The two tasks also differ in the size of the true gap and in the label rates, so
their excess gaps are not on the same footing: with 91 % of positives from 25, little room is left above.

## Behaviour under changed inputs

Trained models, hidden size 256, given modified inputs for prediction only
([`perturbations.csv`](../results/school_age/perturbations.csv)).

| Change | GraphSAGE macro-F1 | GraphSAGE excess gap | Reweighting macro-F1 | Reweighting excess gap |
|---|---|---|---|---|
| None | 0.733 | +14.9 ± 1.9 | 0.712 | +0.7 ± 2.9 |
| Gaussian noise on the features, σ = 0.1 | 0.734 | +14.9 ± 1.9 | 0.711 | +0.7 ± 2.9 |
| Gaussian noise on the features, σ = 0.3 | 0.732 | +14.4 ± 1.9 | 0.709 | +0.1 ± 3.1 |
| Gaussian noise on the features, σ = 0.5 | 0.727 | +13.4 ± 2.2 | 0.704 | −0.6 ± 3.0 |
| 10 % of the edges removed | 0.732 | +14.5 ± 1.8 | 0.709 | 0.0 ± 3.2 |
| 30 % of the edges removed | 0.729 | +13.2 ± 2.0 | 0.704 | −1.2 ± 3.5 |
| 50 % of the edges removed | 0.724 | +11.4 ± 1.9 | 0.697 | −3.3 ± 3.3 |
| 100 % of the edges removed | 0.672 | +4.6 ± 2.1 | 0.626 | −7.3 ± 2.7 |

Removing every edge from a trained GraphSAGE is not the same as training without them: the MLP is the control for that.

## Which features the model uses

Each feature is shuffled among all users, 5 times for each seed, and the loss of macro-F1 is averaged
([`importance.csv`](../results/school_age/importance.csv), hidden size 256).

| Feature | Meaning | Loss of macro-F1 | Correlation with the group |
|---|---|---|---|
| `anglicky` | English | 0.0047 ± 0.0028 | −0.30 |
| `pri chodzi` | while walking | 0.0020 ± 0.0023 | −0.24 |
| `v praci` | at work | 0.0015 ± 0.0015 | +0.07 |
| `pc hry` | computer games | 0.0015 ± 0.0014 | −0.20 |
| `surfovat na sieti a chatovat` | surfing the web and chatting | 0.0013 ± 0.0014 | −0.20 |
| `punk` | punk (music) | 0.0013 ± 0.0015 | −0.14 |
| `na posteli` | in bed | 0.0012 ± 0.0012 | −0.17 |
| `chuda` | thin | 0.0012 ± 0.0010 | −0.17 |

The largest loss is 0.0047, for a macro-F1 of 0.733: no single feature carries the prediction. The ranking is
unstable, as the standard deviations are of the same order as the losses. Permutation also underrates
features that are correlated with others.

## The demo experiment

[`configs/demo.yaml`](../configs/demo.yaml) keeps the 19,340 scorable users and the 104,481 edges between them. `make demo`
runs 3 seeds. These are 10, on 8 CPU cores ([`results/demo`](../results/demo)):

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
