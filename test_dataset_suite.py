import numpy as np

from dataset_suite import inject_symmetric_label_noise
from valuation_game import ArrayLogisticGame


def test_noise_uses_exact_rounded_count_and_changes_only_marked_labels():
    clean = np.tile([0, 1], 10)
    noisy, indices = inject_symmetric_label_noise(clean, 0.2, seed=7)
    assert len(indices) == 4
    assert np.all(noisy[indices] != clean[indices])
    unchanged = np.setdiff1d(np.arange(len(clean)), indices)
    np.testing.assert_array_equal(noisy[unchanged], clean[unchanged])


def test_array_game_has_same_utility_rules_and_empty_removal_value():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    game = ArrayLogisticGame(x, y, x, y, x, y, seed=0)
    assert game(0) == 0.0
    assert game(0b0001) == 0.5
    assert game.test_accuracy([]) == 0.0
    assert game.test_accuracy() >= 0.75
