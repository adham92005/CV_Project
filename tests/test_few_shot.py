from argparse import Namespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from cv_project.detection import crop_best_bird
from cv_project.few_shot import CHECKPOINT, SubclassRecognizer, evaluate_experiment, prepare_images, rank_features


class FewShotTests(unittest.TestCase):
    def test_prototype_ranking_uses_normalized_vit_features(self):
        classes = ["first", "second"]
        centers = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        ranking = rank_features(torch.tensor([[4.0, 1.0]]), centers, classes)
        self.assertEqual([name for name, _ in ranking], ["first", "second"])
        self.assertAlmostEqual(ranking[0][1], 4 / (17 ** 0.5), places=6)

    def test_vit_checkpoint_only_exposes_saved_experiments(self):
        checkpoint = {
            "format_version": 3,
            "settings": {"model_id": "facebook/dinov2-base"},
            "experiments": {"Bird/detected": {"classes": [], "prototypes": torch.empty(0, 2)}},
        }
        with patch("cv_project.few_shot.load_checkpoint", return_value=checkpoint):
            model = SubclassRecognizer(torch.device("cpu"), CHECKPOINT)
        self.assertIs(model.source_for("Bird", "detected"), model)
        self.assertIsNone(model.source_for("Bird", "segmented"))
        self.assertIsNone(model.source_for("Cat", "original"))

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

    def test_evaluation_builds_five_shot_prototypes_without_training_a_backbone(self):
        generator = torch.Generator().manual_seed(5)
        training = {str(index): torch.nn.functional.normalize(torch.randn(11, 8, generator=generator), dim=-1)
                    for index in range(6)}
        validation = {str(index): torch.nn.functional.normalize(torch.randn(5, 8, generator=generator), dim=-1)
                      for index in range(6)}
        paths = {name: [f"{name}/{index}.jpg" for index in range(11)] for name in training}
        state, metrics = evaluate_experiment(training, validation, paths, "Cat", "original",
                                             Namespace(episodes=2), 42)
        self.assertEqual(state["prototypes"].shape, (6, 8))
        self.assertTrue(torch.allclose(state["prototypes"].norm(dim=1), torch.ones(6), atol=1e-6))
        self.assertFalse(set(metrics["base_subclasses"]) & set(metrics["novel_subclasses"]))
        self.assertEqual(metrics["validation_episodes"], 2)


if __name__ == "__main__":
    unittest.main()
