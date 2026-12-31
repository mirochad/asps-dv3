import json

import numpy as np
import pandas as pd
import pytest

import benchmark_large_tmc as large
from benchmark_dataset_cost import matched_quality
from dataset_suite import inject_symmetric_label_noise
from valuation_game import ArrayLogisticGame
from valuation_metrics import noise_scores, ranking, removal_scores


def test_noise_rounding_and_identical_games():
    y = np.arange(12) % 2
    five, first = inject_symmetric_label_noise(y, .05, 0)
    ten, second = inject_symmetric_label_noise(y, .10, 0)
    assert len(first) == 1
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(five, ten)
    assert len(inject_symmetric_label_noise(y, .20, 0)[1]) == 2


def test_ranking_ties_and_no_noise():
    values = np.array([3., 1., 1., 1.])
    np.testing.assert_array_equal(ranking(values), [1, 2, 3, 0])
    assert noise_scores(values, [1, 3]) == dict(noisy_count=2, precision=.5, recall=.5, f1=.5)
    assert np.isnan(noise_scores(values, [])["f1"])


def test_removal_follows_same_order():
    class Game:
        n = 4
        def test_accuracy(self, keep):
            return tuple(keep)
    rows = list(removal_scores(Game(), [3., 1., 1., 1.]))
    assert rows[1]["test_accuracy"] == (3, 2, 1)
    assert rows[6]["test_accuracy"] == (2, 3, 0)


def test_matched_quality_uses_fastest_feasible_budget():
    frame = pd.DataFrame(dict(dataset="a", target_noise_rate=.1, method="TMC",
        budget=[1, 2, 3], budget_unit="permutations", rmse=[.12, .02, .01],
        f1=.5, wall_seconds_median=[1., 2., 4.], wall_seconds_std=.2,
        utility_evaluations=3, model_fits=2))
    table = matched_quality(frame, [.02, .005])
    assert table.budget.iloc[0] == 2
    assert not table.reached.iloc[1]


def test_aggregate_never_starts_workers_for_missing_input(tmp_path, monkeypatch):
    monkeypatch.setattr(large, "_worker_command", lambda *args: pytest.fail("worker started"))
    with pytest.raises(ValueError, match="Incomplete"):
        large.benchmark_large_tmc(tmp_path, aggregate_only=True)


def test_worker_resume_and_round_trip(tmp_path, monkeypatch):
    def game(dataset, n, rate, split, noise_seed=0):
        x = np.arange(n).reshape(-1, 1)
        y = np.arange(n) % 2
        noisy, indices = inject_symmetric_label_noise(y, rate, noise_seed)
        return ArrayLogisticGame(x, noisy, x, y, x, y), y, dict(dataset=dataset,
            n_train=n, target_noise_rate=rate, realized_noise_rate=rate,
            split_seed=split, noise_seed=noise_seed, noisy_indices=indices.tolist())

    monkeypatch.setattr(large, "build_game_data", game)
    monkeypatch.setattr(large, "_plot_large", lambda *args: None)
    folders = [tmp_path / "warmups" / "test" / "noise_0.25" / "n_4",
               large._run_dir(tmp_path, "test", 4, .25, 0),
               large._run_dir(tmp_path, "test", 4, .25, 1)]
    for seed, folder in zip([999999, 0, 1], folders):
        large._run_worker("test", 4, .25, 0, seed, [2], .01, folder)
    marker = folders[0] / "warmup_discarded.json"
    marker.write_text(json.dumps({"discarded": True}))
    points = pd.read_csv(folders[1] / "values.csv")
    points["value"] = [np.nextafter(.1, 1.), .1, .2, .3]
    points.to_csv(folders[1] / "values.csv", index=False)
    args = dict(output=tmp_path, datasets=["test"], noise_rates=[.25], train_sizes=[4],
                estimator_seeds=[0, 1], checkpoints=[2], aggregate_only=True)
    large.benchmark_large_tmc(**args)
    result = pd.read_csv(tmp_path / "values.csv", float_precision="round_trip")
    assert result.value.iloc[0] > result.value.iloc[1]
    config = folders[0] / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "tolerance": 0.}))
    with pytest.raises(ValueError, match="Incomplete"):
        large.benchmark_large_tmc(**args)


def test_small_suite_end_to_end(tmp_path, monkeypatch):
    import benchmark_dataset_suite as suite

    class AdditiveGame:
        n = 12
        fits = 0
        calls = 0

        def __call__(self, mask):
            self.calls += 1
            return sum(i + 1 for i in range(12) if mask & (1 << i)) / 78

        def test_accuracy(self, keep):
            return sum(i + 1 for i in keep) / 78

    def build(*args, **kwargs):
        return AdditiveGame(), None, dict(noisy_indices=[0], realized_noise_rate=1/12)

    monkeypatch.setattr(suite, "build_game_data", build)
    monkeypatch.setattr(suite, "DATASETS", ["2dplanes"])
    monkeypatch.setattr(suite, "NOISE_RATES", [.05])
    monkeypatch.setattr(suite, "PERMUTATIONS", [2])
    monkeypatch.setattr(suite, "STRATIFIED_ROUNDS", [1])
    frame = suite.benchmark_dataset_suite(tmp_path, tolerance=0.)
    assert len(frame) == 7
    assert frame[frame.method == "Exact"].utility_evaluations.item() == 4096
    assert frame[frame.method == "TMC"].utility_evaluations.eq(26).all()
    assert frame[frame.method == "Stratified"].utility_evaluations.eq(288).all()
    assert frame.rmse.max() < 1e-12
    assert frame.f1.eq(1).all()
    assert len(pd.read_csv(tmp_path / "point_removal.csv")) == 70
    np.testing.assert_allclose(pd.read_csv(tmp_path / "stability.csv").spearman, 1)
