import torch
from torch import nn

from ordinal_cqr.explainability import APSWrapper, randomized_aps_prediction_sets
from ordinal_cqr.explainability.poshoc_uc import (
    _aps_scores,  # pyright: ignore[reportPrivateUsage]
)


class _LogitTableModel(nn.Module):
    """Returns precomputed logits sliced by the input batch indices."""

    logits: torch.Tensor

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.register_buffer("logits", logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits[x.long()]


def test_randomized_aps_scores_follow_romano2020_formula() -> None:
    probs = torch.tensor([[0.5, 0.3, 0.2], [0.25, 0.25, 0.5]])
    u = torch.tensor([[0.4], [0.5]])

    scores = _aps_scores(probs, u=u)

    # Row 0 sorted: class 0 (0.5), class 1 (0.3), class 2 (0.2)
    expected_row0 = torch.tensor([0.4 * 0.5, 0.5 + 0.4 * 0.3, 0.8 + 0.4 * 0.2])
    # Row 1 sorted (stable tie-break): class 2 (0.5), class 0 (0.25), class 1 (0.25)
    expected_row1 = torch.tensor([0.5 + 0.5 * 0.25, 0.75 + 0.5 * 0.25, 0.5 * 0.5])
    torch.testing.assert_close(scores[0], expected_row0)
    torch.testing.assert_close(scores[1], expected_row1)


def test_pooled_and_mondrian_aps_share_identical_set_construction() -> None:
    probs = torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.7, 0.2]])
    u = torch.tensor([[0.8], [0.2]])
    q_scalar = 0.55
    q_vec = torch.full((3,), q_scalar)

    pooled_sets = randomized_aps_prediction_sets(probs, q_scalar, u=u)
    mondrian_sets = randomized_aps_prediction_sets(probs, q_vec, u=u)

    assert torch.equal(pooled_sets, mondrian_sets)
    # Row 0: 0.8 * 0.6 = 0.48 <= 0.55 -> {0}; Row 1: 0.2 * 0.7 = 0.14 <= 0.55 -> {1}
    assert torch.equal(
        pooled_sets, torch.tensor([[True, False, False], [False, True, False]])
    )


def test_aps_allows_empty_sets_by_default_and_supports_fallback() -> None:
    probs = torch.tensor([[0.8, 0.2]])
    u = torch.tensor([[0.9]])  # E(x, 0; u) = 0.72 > 0.50

    allow_empty = randomized_aps_prediction_sets(probs, 0.50, u=u)
    disallow_empty = randomized_aps_prediction_sets(
        probs, 0.50, u=u, disallow_zero_sets=True
    )

    assert torch.equal(allow_empty, torch.tensor([[False, False]]))
    assert torch.equal(disallow_empty, torch.tensor([[True, False]]))


def test_aps_and_maps_achieve_tight_coverage_on_exchangeable_data() -> None:
    gen = torch.Generator().manual_seed(1234)
    n_cal, n_test, num_classes = 2000, 4000, 4
    alpha = 0.10

    # Imbalanced class priors with calibrated softmax probabilities
    priors = torch.tensor([0.55, 0.25, 0.15, 0.05])
    total = n_cal + n_test
    logits_all = torch.log(priors).unsqueeze(0).expand(total, num_classes) + 1.5 * torch.randn(
        (total, num_classes), generator=gen
    )
    probs_all = torch.softmax(logits_all, dim=1)
    y_all = torch.multinomial(probs_all, num_samples=1, generator=gen).squeeze(1)

    model = _LogitTableModel(logits_all)
    cal_idx = torch.arange(n_cal)
    test_idx = torch.arange(n_cal, total)
    cal_loader = [(cal_idx, torch.zeros_like(cal_idx, dtype=torch.float32), y_all[cal_idx])]
    test_batch = (test_idx, torch.zeros_like(test_idx, dtype=torch.float32), y_all[test_idx])

    aps = APSWrapper(model, num_classes=num_classes, alpha=alpha, class_wise=False, seed=7)
    aps.calibrate(cal_loader)
    aps_out = aps.predict_step(test_batch, 0)
    aps_cov = float(
        aps_out["prediction_set"].gather(1, y_all[test_idx].unsqueeze(1)).float().mean().item()
    )
    assert 0.88 <= aps_cov <= 0.93

    m_aps = APSWrapper(model, num_classes=num_classes, alpha=alpha, class_wise=True, seed=7)
    m_aps.calibrate(cal_loader)
    maps_out = m_aps.predict_step(test_batch, 0)
    maps_hits = maps_out["prediction_set"].gather(1, y_all[test_idx].unsqueeze(1)).squeeze(1)
    for k in range(num_classes):
        class_cov = float(maps_hits[y_all[test_idx] == k].float().mean().item())
        assert class_cov >= 0.84


def test_maps_handles_empty_class_with_infinite_threshold_and_is_seed_reproducible() -> None:
    logits = torch.log(torch.tensor([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1]]))
    model = _LogitTableModel(logits)
    x = torch.tensor([0, 1])
    y = torch.tensor([0, 0])  # Classes 1 and 2 have no calibration samples
    loader = [(x, torch.zeros_like(x, dtype=torch.float32), y)]

    w1 = APSWrapper(model, num_classes=3, alpha=0.1, class_wise=True, seed=42)
    w2 = APSWrapper(model, num_classes=3, alpha=0.1, class_wise=True, seed=42)
    w1.calibrate(loader)
    w2.calibrate(loader)

    assert torch.isinf(w1.q_hats).all()
    out1 = w1.predict_step((x, torch.zeros_like(x, dtype=torch.float32), y), 0)
    out2 = w2.predict_step((x, torch.zeros_like(x, dtype=torch.float32), y), 0)
    assert out1["prediction_set"].all()
    assert torch.equal(out1["prediction_set"], out2["prediction_set"])
