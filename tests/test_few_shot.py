import unittest

import torch
from torch.nn import functional as F

from cv_project.few_shot import (PKBatchSampler, batch_hard_triplet, calibrate_threshold, group_by_class,
                                 run_episodes, subclass_split)


def clusters(classes=8, per_class=10, dim=16, noise=0.05, seed=0):
    generator = torch.Generator().manual_seed(seed)
    centres = F.normalize(torch.randn(classes, dim, generator=generator), dim=-1)
    rows, vectors = [], []
    for c in range(classes):
        for _ in range(per_class):
            vectors.append(F.normalize(centres[c] + noise * torch.randn(dim, generator=generator), dim=-1))
            rows.append({"subclass": f"s{c}"})
    return torch.stack(vectors), rows


class FewShotTests(unittest.TestCase):
    def test_triplet_loss_is_zero_when_species_are_far_apart_and_positive_when_mixed(self):
        good = F.normalize(torch.tensor([[1., 0.], [1., 0.01], [-1., 0.], [-1., 0.01]]), dim=-1)
        labels = torch.tensor([0, 0, 1, 1])
        self.assertEqual(batch_hard_triplet(good, labels, 0.3)[0].item(), 0.0)
        bad = F.normalize(torch.tensor([[1., 0.], [-1., 0.], [1., 0.01], [-1., 0.01]]), dim=-1)
        self.assertGreater(batch_hard_triplet(bad, labels, 0.3)[0].item(), 0.0)

    def test_pk_sampler_gives_p_species_with_k_images_each(self):
        labels = [i // 6 for i in range(60)]
        for batch in PKBatchSampler(labels, 4, 3, batches=5, seed=1):
            counts = {}
            for index in batch:
                counts[labels[index]] = counts.get(labels[index], 0) + 1
            self.assertEqual(sorted(counts.values()), [3, 3, 3, 3])

    def test_episodes_on_clean_clusters_are_perfect_and_use_prototypes(self):
        vectors, rows = clusters()
        pool = group_by_class(vectors, rows)
        result = run_episodes(pool, pool, sorted(pool), ways=5, shots=5, queries=3, count=20, seed=0)
        self.assertEqual(result["mean"], 1.0)
        self.assertEqual(result["nn_mean"], 1.0)

    def test_threshold_separates_same_and_different_pairs(self):
        vectors, rows = clusters()
        info = calibrate_threshold(vectors, rows)
        self.assertEqual(info["f1"], 1.0)
        self.assertGreater(info["threshold"], info["mean_different_similarity"])
        self.assertLess(info["threshold"], info["mean_same_similarity"])

    def test_species_split_is_deterministic_and_disjoint(self):
        manifest = {"splits": {"train": [{"label": "Bird", "subclass": f"b{i}"} for i in range(20)]}}
        import tempfile, pathlib
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder, patch("cv_project.few_shot.fingerprint", return_value={"sha256": "x"}):
            path = pathlib.Path(folder) / "split.json"
            first = subclass_split(manifest, path, 0.2, 42)
            second = subclass_split(manifest, path, 0.2, 42)     # loads and verifies the saved file
        self.assertEqual(first, second)
        self.assertEqual(len(first["novel"]), 4)
        self.assertFalse(set(first["base"]) & set(first["novel"]))


if __name__ == "__main__":
    unittest.main()
