"""The metrics of the study, each defined once. Groups are 0 and 1; gaps are group 1 minus group 0."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

PROBE_THREADS = 4


def group_gap(values: np.ndarray, sensitive: np.ndarray) -> float:
    """Mean of ``values`` in group 1 minus mean in group 0, in percentage points."""
    return 100 * float(values[sensitive == 1].mean() - values[sensitive == 0].mean())


def excess_gap(predictions: np.ndarray, labels: np.ndarray, sensitive: np.ndarray) -> float:
    """Predicted gap minus true gap, in points.

    With a positive true gap, as in the published experiments, a positive value means that the model widens
    it. With a negative true gap, a positive value means the opposite: the model narrows or reverses it.

    ``predictions`` are labels, or probabilities to measure the gap before the 0.5 threshold is applied.
    """
    return group_gap(predictions, sensitive) - group_gap(labels, sensitive)


def demographic_parity_difference(predictions: np.ndarray, sensitive: np.ndarray) -> float:
    """Absolute difference between the groups' rates of positive predictions, between 0 and 1."""
    return abs(group_gap(predictions, sensitive)) / 100


def equal_opportunity_difference(predictions: np.ndarray, labels: np.ndarray, sensitive: np.ndarray) -> float:
    """Absolute difference between the groups' true positive rates, between 0 and 1."""
    positives = labels == 1
    return abs(group_gap(predictions[positives], sensitive[positives])) / 100


def sensitive_leakage(
    train_embeddings: np.ndarray,
    train_sensitive: np.ndarray,
    test_embeddings: np.ndarray,
    test_sensitive: np.ndarray,
    seed: int,
) -> float:
    """Test AUC of a linear probe that reads the group from the embeddings (0.5: nothing to read).

    The probe is trained on a subsample with equal group sizes.
    """
    rng = np.random.default_rng(seed)
    size = np.bincount(train_sensitive).min()
    balanced = np.concatenate(
        [rng.choice(np.flatnonzero(train_sensitive == group), size=size, replace=False) for group in (0, 1)]
    )
    probe = LogisticRegression(max_iter=1000, random_state=seed)
    with threadpool_limits(limits=PROBE_THREADS):
        probe.fit(train_embeddings[balanced], train_sensitive[balanced])
        scores = probe.predict_proba(test_embeddings)[:, 1]
    return float(roc_auc_score(test_sensitive, scores))


def assortativity(edge_index: np.ndarray, sensitive: np.ndarray) -> float:
    """Newman's assortativity: 1 when edges stay inside groups, 0 when they ignore the groups."""
    source, target = sensitive[edge_index[0]], sensitive[edge_index[1]]
    mixing = np.bincount(source * 2 + target, minlength=4).reshape(2, 2) / source.size
    by_chance = float(mixing.sum(axis=1) @ mixing.sum(axis=0))
    return (float(np.trace(mixing)) - by_chance) / (1 - by_chance)
