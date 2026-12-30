# Does a graph neural network amplify a group gap?

Two age groups declare different levels of education, and a model trained on their social network can
exaggerate that difference. This project measures by how much, checks how much of it comes from the graph, and
compares five corrections. The answer turned out to depend on how the label is defined.

![Excess gap of each method, seed by seed](docs/excess_gap.png)

The task: on Pokec-z, a Slovak social network, predict whether a user declares secondary school as their level of
education. In the data, 38 % of the under-25s do and 71 % of the others, a gap of 33.1 points. The **excess gap**
is the gap in the model's answers minus the gap in the data.

| Excess gap in points, mean ± standard deviation over 10 seeds | Predicted labels | Probabilities, before the 0.5 threshold | Labels, without university-only users |
|---|---|---|---|
| MLP, same features, no graph | **+9.2 ± 1.9** | −6.0 ± 1.3 | −5.9 ± 1.4 |
| GraphSAGE | **+14.0 ± 2.5** | **−0.2 ± 1.9** | +0.8 ± 0.7 |
| GraphSAGE + resampling | +2.0 ± 3.1 | −6.3 ± 5.1 | −3.5 ± 1.2 |
| GraphSAGE + reweighting | +1.6 ± 2.4 | −8.1 ± 4.0 | −5.3 ± 1.7 |

**With the original label, GraphSAGE widens the gap in its yes-or-no answers but, on average, not in its probabilities.
A model without the graph already shows 65 % of that excess.**

- **What the graph adds** is the difference between GraphSAGE and the MLP on the same split: 4.9 ± 3.1 points, positive on
  10 of 10 seeds (from +0.2 to +12.4). It also improves macro-F1 by 3.9 points.
- **The excess depends on the label.** The original filter counts users who only declared university as negatives, although
  they finished secondary school. Without them the gap in the data is 51.8 points and GraphSAGE's excess is
  +0.8 ± 0.7. The graph still adds 6.7 ± 1.2 points, positive on 10 of 10 seeds.
- **A correction can overshoot.** Resampling and reweighting remove most of the excess of the first task on average, for
  about 2 points of macro-F1. On the second there is little to cancel, and they push the gap below that of the data.

The full tables, with FairDrop, a FairGNN variant and INLP, are in [docs/results.md](docs/results.md).

## Try it

```bash
git clone https://github.com/julienlafrance/pokec-gnn-bias-amplification
cd pokec-gnn-bias-amplification
make data    # installs the environment, then downloads Pokec-z (50 MB) and checks it
make demo    # trains 9 models on the CPU: 2 to 4 minutes on 8 cores
```

You need Linux, `make`, `git` and [uv](https://docs.astral.sh/uv/), which installs Python. No GPU and no account.
The demo keeps only the 19,340 users who can be scored, and ends with:

```
9 models trained in 199 s on cpu
True gap: +33.05 points
method       hidden  macro-F1  excess gap (points)
mlp             256     0.691           +9.3 ± 2.1
graphsage       256     0.725          +11.7 ± 1.4
reweighting     256     0.706           -1.9 ± 0.0
Written to output/demo/
```

It shows the excess of the first task and its correction. On this smaller graph GraphSAGE and the MLP are close, so it
does not show what the graph adds. `make test` runs the tests on synthetic data, without any download.

## How it works

Each run trains a model from scratch on 60 % of the scorable users, picks the best epoch on another 20 %, and scores it
once on the last 20 %. The seed changes the split, the initial weights and the sampling. [docs/method.md](docs/method.md)
defines the label, the groups, the metrics and the corrections.

Three choices worth a look:

- **A control without the graph.** The first version of the study attributed the excess to message passing without
  testing it. The MLP has the width, depth, features and splits of GraphSAGE.
- **A test for a silent failure.** Resampling returns indices with duplicates. An earlier version turned them into a
  boolean mask, which removes the duplicates: the method ran, and equalled the baseline.
  [`test_corrections_reach_training.py`](tests/test_corrections_reach_training.py) fails on that version.
- **An experiment is a file.** Label, groups, scorable users, removed features and methods are in
  [`configs/`](configs). The last column of the table above is a change of configuration, not of code.

Start reading at [`experiment.py`](src/pokec_fairness/experiment.py), then [`metrics.py`](src/pokec_fairness/metrics.py).

```
configs/              the experiments, one YAML file each
src/pokec_fairness/   data, models, training loop, corrections, metrics, probes, command line
scripts/              counts quoted in the documentation
tests/                unit and end-to-end tests on a synthetic graph
results/              scores of every trained model, summaries, hardware and library versions
docs/                 method, results, decisions
```

## Reproduce the results

```bash
make install-cuda
make results DEVICE=cuda   # 10 minutes on an RTX 4090
```

This trains the 180 models of the tables and probes 20 more, then rewrites `results/` and the figure. `make results` alone
uses the CPU; it was not timed to the end, and one GraphSAGE training took 79 s on average on 8 cores. The published files
come from the commit written in [`run.json`](results/school_age/run.json).

Two runs on the same machine give the same scores. Between the GPU and a CPU, the excess gap of a single seed moved by up to
5.1 points, and the mean over 10 seeds by 0.5 at most ([`results/school_age_cpu`](results/school_age_cpu)).

## Limitations

- **One dataset and one pair of groups, chosen for their excess.** Secondary school × age ranked second among 549 pairs
  of label and group. Over all the pairs, the median excess was −0.1 points: amplification is not the rule here
  ([how they were chosen](docs/decisions.md)).
- **The ± are not confidence intervals.** Every seed splits the same users again.
- **An excess gap of zero is not fairness.** It means that the model reproduces the gap in the data, whatever the
  reasons for that gap.
- **The profiles describe real people, some of them children**: 4.4 % of the known ages are below 13. This repository
  holds aggregates only.

## Data and licence

Pokec comes from [SNAP](https://snap.stanford.edu/data/soc-Pokec.html) (Takac and Zabovsky, 2012). `make data` downloads the
Pokec-z subset from the [FairGNN repository](https://github.com/EnyanDai/FairGNN) (Dai and Wang, 2021), at a fixed commit.
That repository has no licence, so nothing from it is copied here.

This repository is a rework of a team course project. The code is released under the [MIT licence](LICENSE), which does not
cover the data.
