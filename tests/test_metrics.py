"""Metrics against values worked out by hand."""

import numpy as np
import pytest

from pokec_fairness import metrics

# Group 0: 1 label out of 4 is positive, 1 prediction out of 4.
# Group 1: 2 labels out of 4 are positive, 3 predictions out of 4.
GROUPS = np.array([0, 0, 0, 0, 1, 1, 1, 1])
LABELS = np.array([1, 0, 0, 0, 1, 1, 0, 0])
PREDICTIONS = np.array([0, 1, 0, 0, 1, 1, 1, 0])


def test_group_gap_is_signed_and_in_points():
    assert metrics.group_gap(LABELS, GROUPS) == pytest.approx(25.0)
    assert metrics.group_gap(LABELS, 1 - GROUPS) == pytest.approx(-25.0)


def test_excess_gap_is_predicted_gap_minus_true_gap():
    # Predicted gap 75 - 25 = 50 points, true gap 50 - 25 = 25 points.
    assert metrics.excess_gap(PREDICTIONS, LABELS, GROUPS) == pytest.approx(25.0)


def test_excess_gap_reads_the_other_way_when_the_true_gap_is_negative():
    # Groups swapped: true gap -25 points, predicted gap -50. The gap doubles and the excess is negative.
    assert metrics.excess_gap(PREDICTIONS, LABELS, 1 - GROUPS) == pytest.approx(-25.0)
    # A model that predicts the same for everyone narrows the gap, and the excess is positive.
    assert metrics.excess_gap(np.zeros(8), LABELS, 1 - GROUPS) == pytest.approx(25.0)


def test_threshold_alone_can_widen_a_gap():
    # Every probability is the label rate of its group, the best guess without any feature.
    groups = np.repeat([0, 1], 10)
    labels = np.array([1] * 4 + [0] * 6 + [1] * 7 + [0] * 3)
    probabilities = np.where(groups == 1, 0.7, 0.4)
    assert metrics.excess_gap(probabilities, labels, groups) == pytest.approx(0.0)
    # After the threshold: 100% positive in group 1, 0% in group 0, for a true gap of 30 points.
    assert metrics.excess_gap(probabilities > 0.5, labels, groups) == pytest.approx(70.0)


def test_perfect_predictions_have_no_excess_but_a_demographic_parity_difference():
    assert metrics.excess_gap(LABELS, LABELS, GROUPS) == 0.0
    assert metrics.demographic_parity_difference(LABELS, GROUPS) == pytest.approx(0.25)


def test_equal_opportunity_only_looks_at_positive_labels():
    # True positive rates: 0 out of 1 in group 0, 2 out of 2 in group 1.
    assert metrics.equal_opportunity_difference(PREDICTIONS, LABELS, GROUPS) == pytest.approx(1.0)


def test_leakage_separates_readable_from_unrelated_embeddings():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 2, 2_000)
    noise = rng.normal(size=(2_000, 4))
    readable = noise + 10 * groups[:, None]
    train, test = slice(0, 1_000), slice(1_000, None)

    def leakage(embeddings):
        return metrics.sensitive_leakage(
            embeddings[train], groups[train], embeddings[test], groups[test], seed=0
        )

    assert leakage(readable) == pytest.approx(1.0)
    assert leakage(noise) == pytest.approx(0.5, abs=0.06)


@pytest.mark.parametrize(
    ("edges", "expected"),
    [
        ([[0, 1, 2, 3], [1, 0, 3, 2]], 1.0),
        ([[0, 1, 2, 3], [2, 3, 0, 1]], -1.0),
        # Mixing matrix [[3/8, 1/8], [1/8, 3/8]]: (6/8 - 1/2) / (1 - 1/2) = 1/2.
        ([[0, 0, 1, 0, 2, 2, 3, 2], [1, 1, 0, 2, 3, 3, 2, 0]], 0.5),
    ],
)
def test_assortativity(edges, expected):
    assert metrics.assortativity(np.array(edges), np.array([0, 0, 1, 1])) == pytest.approx(expected)
