from argparse import Namespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn

from cv_project.detection import crop_best_bird
from cv_project.few_shot import (
    CHECKPOINT, FINETUNED_CHECKPOINT, EMBEDDING_SIZE, SubclassRecognizer,
    fit_experiment, prepare_images, rank_features, rank_subclasses,
)


class FewShotTests(unittest.TestCase):
    def test_nearest_support_can_recover_a_view_averaged_out_by_prototype(self):
        query = torch.tensor([[1.0, 0.0]])
        centers = torch.tensor([[0.6, 0.8], [0.7, 0.71414284]])
        support = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.7, 0.71414284], [0.7, 0.71414284]]])
        self.assertEqual(rank_features(query, nn.Identity(), centers, ["a", "b"])[0][0], "b")
        self.assertEqual(rank_features(query, nn.Identity(), centers, ["a", "b"], support, 0.5)[0][0], "a")

    def test_default_bird_checkpoint_falls_back_for_pets(self):
        checkpoints = {
            FINETUNED_CHECKPOINT: {"format_version": 2, "experiments": {"Bird/detected": {}}},
            CHECKPOINT: {"experiments": {"Cat/original": {}}},
        }
        with patch("cv_project.few_shot.preferred_checkpoint", return_value=FINETUNED_CHECKPOINT), \
             patch("cv_project.few_shot.load_checkpoint", side_effect=checkpoints.__getitem__):
            model = SubclassRecognizer(torch.device("cpu"))
            self.assertIs(model.source_for("Bird", "detected"), model)
            self.assertIs(model.source_for("Cat", "original"), model.fallback)
            self.assertIsNotNone(model.fallback)
            self.assertIsNone(model.source_for("Dog", "segmented"))
            explicit = SubclassRecognizer(torch.device("cpu"), FINETUNED_CHECKPOINT)
            self.assertIsNone(explicit.source_for("Cat", "original"))

    def test_detection_crops_top_bird_and_clips_padding(self):
        image = Image.new("RGB", (40, 30), (12, 34, 56))
        result = {
            "boxes": torch.tensor([[0, 0, 40, 30], [25, 20, 40, 30], [2, 2, 10, 10]]),
            "labels": torch.tensor([1, 16, 16]),
            "scores": torch.tensor([0.99, 0.8, 0.4]),
        }
        crop = crop_best_bird(image, result, bird_label=16, threshold=0.2)
        self.assertEqual(crop.size, (17, 11))
        self.assertIsNone(crop_best_bird(image, result, bird_label=16, threshold=0.9))

    def test_segmented_input_preserves_rgb_and_reports_empty_mask(self):
        class Segmenter:
            def logits(self, images):
                return range(len(images))

            def pixel_labels(self, logits, image):
                mask = Image.new("L", image.size)
                if logits == 0:
                    mask.putpixel((1, 1), 1)  # Bird
                return mask

        image = Image.new("RGB", (2, 2), (12, 34, 56))
        foreground, missing = prepare_images([image, image], "Bird", "segmented", segmenter=Segmenter())
        self.assertEqual(foreground.getpixel((1, 1)), (12, 34, 56))
        self.assertEqual(foreground.getpixel((0, 0)), (0, 0, 0))
        self.assertIsNone(missing)

    def test_episode_updates_tail_and_keeps_novel_classes_disjoint(self):
        rng = torch.Generator().manual_seed(5)
        training = {str(i): torch.randn(11, 8, generator=rng) for i in range(6)}
        validation = {str(i): torch.randn(5, 8, generator=rng) for i in range(6)}
        paths = {name: [f"{name}/{i}.jpg" for i in range(11)] for name in training}
        tail = nn.Linear(8, 8).requires_grad_(False)
        before = tail.weight.detach().clone()
        args = Namespace(embedding_size=EMBEDDING_SIZE, dropout=0.15, backbone_lr=2e-5, head_lr=7.5e-4,
                         scale=18.0, train_episodes=2, val_episodes=2, batch_size=16, nearest_support_weight=0.5)
        checkpoint, metrics = fit_experiment(tail, training, validation, paths, "Cat", "original", args, 42,
                                             torch.device("cpu"))
        self.assertTrue(torch.equal(tail.weight, before))
        self.assertFalse(torch.equal(checkpoint["encoder_tail"]["weight"], before))
        self.assertFalse(set(metrics["base_subclasses"]) & set(metrics["novel_subclasses"]))
        self.assertTrue(torch.allclose(checkpoint["prototypes"].norm(dim=1), torch.ones(6), atol=1e-6))
        feature = torch.zeros(1, 8)
        self.assertEqual(len(rank_subclasses(feature, checkpoint, torch.device("cpu"))), 3)

    def test_legacy_linear_head_remains_loadable(self):
        projection = nn.Linear(2, 2, bias=False)
        projection.weight.data.copy_(torch.eye(2))
        experiment = {"projection": projection.state_dict(), "prototypes": torch.eye(2), "classes": ["a", "b"]}
        self.assertEqual(rank_subclasses(torch.tensor([[0.0, 1.0]]), experiment, torch.device("cpu")),
                         [("b", 1.0), ("a", 0.0)])


if __name__ == "__main__":
    unittest.main()
