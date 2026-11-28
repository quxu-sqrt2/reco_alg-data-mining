"""Small graph checks run when optional training dependencies are installed."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_goodreads_graph import LightGCN, make_adjacency, sample_unobserved
from run_goodreads_benchmark import cf_scores, latent_scores, scaled
from recommender.ranking import top_catalog


def test_bpr_learns_to_rank_observed_preference():
    torch.manual_seed(17)
    positive = csr_matrix(np.array([[1, 0, 0], [1, 1, 0]], np.float32))
    adjacency = make_adjacency(positive, "cpu")
    model = LightGCN(2, 3, 8, 2, adjacency)
    optimizer = torch.optim.Adam(model.parameters(), lr=.03)
    initial = None
    for _ in range(40):
        users, items = model()
        margin = (users[0] * (items[0] - items[2])).sum()
        if initial is None:
            initial = margin.item()
        loss = torch.nn.functional.softplus(-margin)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert margin.item() > initial + 1
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_negative_sampling_never_treats_observed_dislikes_as_unobserved():
    # Both the positive item 0 and explicit dislike 1 are excluded.
    seen = csr_matrix(np.array([[1, 1, 0, 0]], dtype=bool))
    samples = sample_unobserved(np.zeros(500, int), np.arange(4), seen, np.random.default_rng(1))
    assert set(samples.tolist()) == {2, 3}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_catalog_cf_matches_hand_computed_cosines(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    positive = csr_matrix(np.array([[1, 0, 0], [1, 1, 0]], np.float32))
    expected = np.array([[1, 1 / np.sqrt(2), 0], [1 + 1 / np.sqrt(2), 1 + 1 / np.sqrt(2), 0]])
    np.testing.assert_allclose(cf_scores(positive, positive, [0, 1], device), expected, atol=1e-6)


def test_cuda_ranking_matches_cpu_including_ties_masks_and_padding():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    ev = {"pool": np.array([0, 1, 2, 3]), "seen": csr_matrix([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]])}
    scores = np.array([[99, 2, 2, 2, 100], [2, 99, 1, 3, 100]], np.float32)
    np.testing.assert_array_equal(top_catalog(scores, ev, 5, "cuda"), top_catalog(scores, ev, 5))
    np.testing.assert_allclose(scaled(scores, ev, "cuda").cpu().numpy(), scaled(scores, ev), atol=1e-5)
    np.testing.assert_allclose(latent_scores(scores, scores, [0, 1], "cuda").cpu().numpy(),
                               latent_scores(scores, scores, [0, 1]), atol=1e-5)
