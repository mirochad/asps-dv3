"""Common ranking and point-removal conventions for both dataset suites."""
import numpy as np


def ranking(values):
    """Ascending value, then ascending training index. Reverse for high-first."""
    return np.argsort(values, kind="stable")


def noise_scores(values, noisy_indices):
    k = len(noisy_indices)
    if not k:
        return dict(noisy_count=0, precision=np.nan, recall=np.nan, f1=np.nan)
    # Both the predicted set and the true set contain exactly k distinct points.
    hits = np.isin(ranking(values)[:k], noisy_indices).sum()
    score = float(hits / k)
    return dict(noisy_count=k, precision=score, recall=score, f1=score)


def removal_scores(game, values):
    ascending = ranking(values)
    for name, order in (("high_value_first", ascending[::-1]),
                        ("low_value_first", ascending)):
        for fraction in (0., .25, .5, .75, 1.):
            count = round(fraction * game.n)
            yield dict(removal_order=name, fraction_removed=count / game.n,
                       points_removed=count, test_accuracy=game.test_accuracy(order[count:]))
