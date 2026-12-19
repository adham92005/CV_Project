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


class ScratchInitialisationTests(unittest.TestCase):
    def test_scratch_and_finetuned_files_never_collide(self):
        from cv_project.few_shot import artifact_stem, default_checkpoint
        for variant in ("detected", "segmented"):
            self.assertEqual(artifact_stem(variant, "finetuned"), f"bird_fewshot_{variant}")        # extra experiment keeps its names
            self.assertEqual(artifact_stem(variant, "scratch"), f"bird_fewshot_scratch_{variant}")
            self.assertNotEqual(default_checkpoint(variant, "scratch"), default_checkpoint(variant, "finetuned"))
            self.assertEqual(default_checkpoint(variant), default_checkpoint(variant, "scratch"))   # scratch is the default

    def test_required_scripts_default_to_the_scratch_checkpoints(self):
        from cv_project.inference import default_paths
        paths = default_paths()
        self.assertEqual(paths.bird_a.name, "bird_fewshot_scratch_detected.pt")
        self.assertEqual(paths.bird_b.name, "bird_fewshot_scratch_segmented.pt")

    def test_only_the_gui_selector_asks_for_the_finetuned_extra_models(self):
        from cv_project.inference import default_paths
        extra = default_paths("finetuned")
        self.assertEqual((extra.bird_a.name, extra.bird_b.name), ("bird_fewshot_detected.pt", "bird_fewshot_segmented.pt"))
        self.assertEqual(extra.classifier, default_paths().classifier)       # every other stage is shared

    def test_embedder_without_pretrained_requests_no_weights_and_is_random(self):
        from unittest.mock import patch
        from cv_project import classifier
        from cv_project.few_shot import Embedder
        real = classifier.convnext_tiny
        with patch.object(classifier, "convnext_tiny", side_effect=real) as spy:
            Embedder(8, pretrained=False)
        self.assertIsNone(spy.call_args.kwargs["weights"])
        torch.manual_seed(0); a = Embedder(8, pretrained=False)
        torch.manual_seed(1); b = Embedder(8, pretrained=False)
        self.assertFalse(torch.equal(next(a.parameters()), next(b.parameters())))

    def test_scratch_config_uses_one_learning_rate_and_more_epochs(self):
        from cv_project.few_shot import CONFIG, SCRATCH_CONFIG
        self.assertEqual(SCRATCH_CONFIG["lr_backbone"], SCRATCH_CONFIG["lr_head"])
        self.assertGreater(SCRATCH_CONFIG["epochs"], CONFIG["epochs"])

    def test_recognizer_reports_its_initialisation(self):
        import tempfile, pathlib
        from cv_project.few_shot import BirdRecognizer, Embedder
        model = Embedder(8, pretrained=False)
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "m.pt"
            torch.save({"state": model.state_dict(), "embedding_dim": 8, "classes": ["a"], "prototypes": torch.zeros(1, 8),
                        "threshold": 0.5, "image_size": 224, "init": "scratch"}, path)
            self.assertEqual(BirdRecognizer(path, torch.device("cpu")).init, "scratch")


class CollapseGuardTests(unittest.TestCase):
    @staticmethod
    def rows(losses, active=1.0, cosine=0.2):
        return [{"epoch": i + 1, "train_triplet_loss": loss, "train_active_triplets": active, "mean_pairwise_cosine": cosine}
                for i, loss in enumerate(losses)]

    def test_loss_stuck_at_the_margin_with_all_triplets_violating_is_detected(self):
        from cv_project.few_shot import detect_collapse
        history = self.rows([0.6, 0.3027, 0.3013, 0.3007, 0.3006, 0.3005])      # the real failed run (margin 0.3, warm-up 1)
        self.assertIn("collapse", detect_collapse(history, 0.3, warmup_epochs=1, patience=3))

    def test_guard_waits_for_warmup_and_patience(self):
        from cv_project.few_shot import detect_collapse
        self.assertIsNone(detect_collapse(self.rows([0.2, 0.2, 0.2, 0.2, 0.2]), 0.2, warmup_epochs=3, patience=3))   # only 2 epochs after warm-up
        self.assertIsNone(detect_collapse(self.rows([0.2, 0.2, 0.2, 0.2, 0.2, 0.2], active=0.9), 0.2, warmup_epochs=3, patience=3))

    def test_healthy_training_is_not_flagged(self):
        from cv_project.few_shot import detect_collapse
        history = [{"epoch": i + 1, "train_triplet_loss": 0.2 - 0.02 * i, "train_active_triplets": 1 - 0.1 * i, "mean_pairwise_cosine": 0.3}
                   for i in range(8)]
        self.assertIsNone(detect_collapse(history, 0.2, warmup_epochs=2, patience=3))

    def test_high_mean_cosine_is_detected_even_when_the_loss_moves(self):
        from cv_project.few_shot import detect_collapse
        history = self.rows([0.15] * 6, active=0.8, cosine=0.995)
        self.assertIn("cosine", detect_collapse(history, 0.2, warmup_epochs=1, patience=3))

    def test_embedding_stats_of_a_collapsed_batch(self):
        from cv_project.few_shot import embedding_stats
        collapsed = F.normalize(torch.ones(8, 16) + 1e-6 * torch.randn(8, 16), dim=-1)
        cosine, spread = embedding_stats(collapsed)
        self.assertGreater(cosine, 0.999)
        self.assertLess(spread, 1e-4)
        healthy, _ = clusters(classes=8, per_class=1, noise=0.0)
        self.assertLess(embedding_stats(healthy)[0], 0.9)

    def test_threshold_warning_flags_a_collapsed_calibration(self):
        from cv_project.few_shot import threshold_warning
        self.assertIn("collapsed", threshold_warning(0.99999))
        self.assertIn("no species information", threshold_warning(0.5, {"mean_same_similarity": 0.7, "mean_different_similarity": 0.7}))
        self.assertIsNone(threshold_warning(0.69, {"mean_same_similarity": 0.74, "mean_different_similarity": 0.04}))


class BatchAllLossTests(unittest.TestCase):
    def test_collapsed_embeddings_give_exactly_the_margin(self):
        from cv_project.few_shot import batch_all_triplet
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        same_point = F.normalize(torch.ones(6, 4), dim=-1)
        objective, mean_loss, active = batch_all_triplet(same_point, labels, 0.2)
        self.assertAlmostEqual(mean_loss.item(), 0.2, places=3)
        self.assertAlmostEqual(active.item(), 1.0, places=5)

    def test_separated_species_give_zero_loss_and_gradients_are_finite(self):
        from cv_project.few_shot import batch_all_triplet
        labels = torch.tensor([0, 0, 1, 1])
        points = F.normalize(torch.tensor([[1., 0.], [1., 0.01], [-1., 0.], [-1., 0.01]]), dim=-1).requires_grad_(True)
        objective, mean_loss, active = batch_all_triplet(points, labels, 0.2)
        self.assertEqual(mean_loss.item(), 0.0)
        collapsed = F.normalize(torch.ones(4, 2), dim=-1).requires_grad_(True)
        batch_all_triplet(collapsed, labels, 0.2)[0].backward()
        self.assertTrue(torch.isfinite(collapsed.grad).all())

    def test_resnet_embedder_is_random_unit_length_and_float32(self):
        from cv_project.few_shot import make_model
        model = make_model("resnet18", 32).eval()
        with torch.no_grad():
            out = model(torch.randn(2, 3, 64, 64))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5))
        with self.assertRaises(ValueError):
            make_model("resnet18", 32, pretrained=True)

    def test_scratch_recipe_is_resnet_with_auxiliary_loss(self):
        from cv_project.few_shot import CONFIG, SCRATCH_CONFIG
        self.assertEqual(SCRATCH_CONFIG["arch"], "resnet18")
        self.assertGreater(SCRATCH_CONFIG["cls_weight"], 0)
        self.assertEqual(CONFIG["arch"], "convnext_tiny")          # the extra experiment's recipe is unchanged
        self.assertEqual(CONFIG["mining"], "batch_hard")
