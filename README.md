# Does a graph neural network amplify a group gap?

Two age groups declare different levels of education, and a model trained on their social network can
exaggerate that difference. This project measures by how much, checks how much of it comes from the graph, and
compares five corrections. The answer turned out to depend on how the label is defined.

![Excess gap of each method, seed by seed](docs/excess_gap.png)

The task: on Pokec-z, a Slovak social network, predict whether a user declares secondary school as their level of
education. In the data, 38 % of the under-25s do and 71 % of the others, a gap of 33.1 points. The **excess gap**
is the gap in the model's answers minus the gap in the data.

| Excess gap in points, mean ± standard deviation over 10 seeds | All declared levels | Without university-only users |
|---|---|---|
| Gap in the data | 33.1 | 51.8 |
| MLP, same features, no graph | +9.0 ± 1.8 | −6.6 ± 1.4 |
| GraphSAGE | **+14.9 ± 1.9** | **+1.0 ± 1.9** |
| GraphSAGE + resampling | +0.8 ± 3.1 | −4.1 ± 1.1 |
| GraphSAGE + reweighting | +0.7 ± 2.9 | −5.3 ± 2.2 |

- **The amplification depends on the label.** The original filter counts users who only declared university as
  negatives, although they finished secondary school. Leave them out, and GraphSAGE's excess almost disappears.
- **The graph raises the gap in both cases**, by 5.8 and 7.6 points on average. An MLP that never sees an edge has a lower excess gap on
  10 of 10 seeds with the first label, and on 10 of 10 with the second. The graph also improves macro-F1, by
  3.6 and 6.0 points.
- **A correction is not free of risk.** Resampling and reweighting cancel the excess of the first task on average, for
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
50 passed in 6.94s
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
  [`configs/`](configs). The second column of the table above is a change of configuration, not of code.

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
make results DEVICE=cuda   # 16 minutes on an RTX 3090
```

This trains the 180 models of the tables and probes 20 more, then rewrites `results/` and the figure. `make results` alone
uses the CPU; it was not timed to the end, and one GraphSAGE training took 79 s on average on 8 cores. The published files
come from the commit written in [`run.json`](results/school_age/run.json).

Two runs on the same machine give the same scores. Between the GPU and a CPU, the excess gap of a single seed moved by up to
6.3 points, and the mean over 10 seeds by less than 1 ([`results/school_age_cpu`](results/school_age_cpu)).

## Limitations

- **One dataset and one pair of groups, chosen for their excess.** Secondary school × age ranked second among 549 pairs
  of label and group. Over all the pairs, the
  median excess was −0.1 points: amplification is not the rule here ([how they were chosen](docs/decisions.md)).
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
