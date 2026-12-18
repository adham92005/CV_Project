"""Checks that training and inference share ONE preprocessing implementation."""
import inspect
import unittest

import numpy as np
import torch
from PIL import Image

from cv_project import classifier, preprocessing, train
from cv_project.preprocessing import (LABEL_IDS, PadToSquare, classifier_eval_transform, foreground_image,
                                      letterbox, padded_crop)


class SharedPolicyTests(unittest.TestCase):
    def test_classifier_training_and_inference_use_the_same_function(self):
        self.assertIs(classifier.classifier_eval_transform, preprocessing.classifier_eval_transform)
        self.assertIs(train.classifier_eval_transform, preprocessing.classifier_eval_transform)
        image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (97, 143, 3), dtype=np.uint8))
        self.assertTrue(torch.equal(train.make_set([], 224, False).transform(image),
                                    classifier_eval_transform(224)(image)))

    def test_no_stage_builds_its_own_pixel_pipeline(self):
        for module in (classifier, train):
            source = inspect.getsource(module)
            for forbidden in ("T.Resize", "Normalize(", "CenterCrop(", "ToTensor("):
                self.assertNotIn(forbidden, source, f"{module.__name__} must use cv_project.preprocessing")


class PolicyTests(unittest.TestCase):
    def test_foreground_keeps_pixels_and_zeroes_the_rest(self):
        image = Image.new("RGB", (2, 2), (12, 34, 56))
        labels = Image.new("L", (2, 2), 0)
        labels.putpixel((1, 1), LABEL_IDS["Bird"])
        labels.putpixel((0, 0), LABEL_IDS["Cat"])
        result = foreground_image(image, labels, "Bird")
        self.assertEqual(result.getpixel((1, 1)), (12, 34, 56))
        self.assertEqual(result.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(result.getpixel((1, 0)), (0, 0, 0))

    def test_letterbox_keeps_aspect_and_reports_box(self):
        canvas, box = letterbox(Image.new("RGB", (40, 20), "white"), 32, (1, 2, 3), Image.Resampling.BILINEAR)
        self.assertEqual(canvas.size, (32, 32))
        self.assertEqual(box, (0, 8, 32, 24))
        self.assertEqual(canvas.getpixel((0, 0)), (1, 2, 3))

    def test_pad_to_square_never_crops(self):
        padded = PadToSquare()(Image.new("RGB", (40, 10), "white"))
        self.assertEqual(padded.size, (40, 40))
        self.assertEqual(padded.getpixel((20, 20)), (255, 255, 255))
        self.assertEqual(padded.getpixel((20, 0)), (0, 0, 0))

    def test_detector_crop_pads_ten_percent_and_clips(self):
        image = Image.new("RGB", (40, 30))
        self.assertEqual(padded_crop(image, (25, 20, 40, 30)).size, (17, 11))
        self.assertIsNone(padded_crop(image, (5, 5, 5, 9)))


if __name__ == "__main__":
    unittest.main()
