"""Scoring of deinterleaver output against ground truth.

Metrics
-------
* **ARI** - adjusted Rand index over all pulses (1 = perfect, ~0 = chance).
  Spurious truth pulses and unassigned predicted pulses are each treated as
  singleton clusters, so dumping everything into "unassigned" is not rewarded.
* **Emitter recovery** - fraction of true emitters matched by a predicted
  cluster with pulse-level F1 >= ``f1_min`` (one-to-one greedy matching).
* **False / fragment clusters** - predicted clusters not matched to any emitter.
* **Pulse accuracy** - fraction of true-emitter pulses that land in the
  cluster matched to their own emitter. Unlike ARI it stays meaningful for a
  single-emitter scene.
* **PRI error** - relative error of the reported PRI for recovered emitters
  that have a single nominal PRI (constant, jitter, stagger frame).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .algorithms import DeinterleaveResult
from .scenario import Scenario


@dataclass
class Score:
    ari: float
    pulse_accuracy: float
    recovery: float
    n_true: int
    n_pred: int
    n_recovered: int
    n_false: int
    pri_rel_err: float  # median over recovered emitters with a nominal PRI (nan if none)
    assigned_frac: float  # fraction of true-emitter pulses assigned to some cluster

    def as_dict(self) -> dict:
        return asdict(self)


def _singletonize(labels: np.ndarray) -> np.ndarray:
    out = labels.astype(np.int64).copy()
    neg = out < 0
    out[neg] = (out.max(initial=0) + 1) + np.arange(int(neg.sum()))
    return out


def adjusted_rand_index(truth: np.ndarray, pred: np.ndarray) -> float:
    t, p = _singletonize(truth), _singletonize(pred)
    n = t.size
    if n < 2:
        return 1.0
    _, ti = np.unique(t, return_inverse=True)
    _, pi = np.unique(p, return_inverse=True)
    cont = np.zeros((ti.max() + 1, pi.max() + 1))
    np.add.at(cont, (ti, pi), 1)
    comb = lambda x: x * (x - 1) / 2.0  # noqa: E731
    sum_ij = comb(cont).sum()
    sum_a = comb(cont.sum(1)).sum()
    sum_b = comb(cont.sum(0)).sum()
    expected = sum_a * sum_b / comb(n)
    max_idx = 0.5 * (sum_a + sum_b)
    if max_idx == expected:
        return 1.0
    return float((sum_ij - expected) / (max_idx - expected))


def score(scenario: Scenario, truth_labels: np.ndarray, result: DeinterleaveResult, f1_min: float = 0.8) -> Score:
    truth = np.asarray(truth_labels)
    pred = result.labels
    true_ids = [e for e in range(len(scenario.emitters)) if np.any(truth == e)]
    pred_ids = list(range(result.n_emitters))
    # F1 matrix
    f1 = np.zeros((len(true_ids), len(pred_ids)))
    for a, e in enumerate(true_ids):
        te = truth == e
        for b, c in enumerate(pred_ids):
            pc = pred == c
            tp = np.count_nonzero(te & pc)
            if tp:
                f1[a, b] = 2 * tp / (te.sum() + pc.sum())
    matches: list[tuple[int, int]] = []
    f = f1.copy()
    while f.size and f.max() >= f1_min:
        a, b = np.unravel_index(np.argmax(f), f.shape)
        matches.append((a, b))
        f[a, :] = -1
        f[:, b] = -1
    errs = []
    for a, b in matches:
        nom = scenario.emitters[true_ids[a]].nominal_pri
        if nom:
            errs.append(abs(result.trains[pred_ids[b]].pri_s - nom) / nom)
    real = truth >= 0
    correct = 0
    for a, b in matches:
        correct += np.count_nonzero((truth == true_ids[a]) & (pred == pred_ids[b]))
    return Score(
        ari=adjusted_rand_index(truth, pred),
        pulse_accuracy=correct / max(int(real.sum()), 1),
        recovery=len(matches) / len(true_ids) if true_ids else 1.0,
        n_true=len(true_ids),
        n_pred=len(pred_ids),
        n_recovered=len(matches),
        n_false=len(pred_ids) - len(matches),
        pri_rel_err=float(np.median(errs)) if errs else float("nan"),
        assigned_frac=float(np.mean(pred[real] >= 0)) if real.any() else 1.0,
    )
