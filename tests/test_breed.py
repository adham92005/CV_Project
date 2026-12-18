import unittest

import torch
from PIL import Image

from cv_project.breed import masked_predictions, parent_mask, segmented_input
from cv_project.preprocessing import LABEL_IDS

PARENTS = ["Cat", "Cat", "Dog", "Dog", "Dog"]


class BreedTests(unittest.TestCase):
    def test_other_parents_breeds_are_removed_before_the_softmax(self):
        logits = torch.tensor([[0.0, 1.0, 9.0, 8.0, 7.0]])           # the raw winner is a dog breed
        self.assertEqual(int(logits.argmax(1)), 2)
        self.assertEqual(int(masked_predictions(logits, [{"label": "Cat"}], PARENTS)), 1)
        self.assertEqual(int(masked_predictions(logits, [{"label": "Dog"}], PARENTS)), 2)
        probabilities = logits[0].masked_fill(~parent_mask(PARENTS, "Cat"), float("-inf")).softmax(0)
        self.assertAlmostEqual(float(probabilities[2:].sum()), 0.0)
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=6)

    def test_segmented_input_keeps_parent_pixels_black_elsewhere_and_reports_empty(self):
        image = Image.new("RGB", (2, 2), (10, 20, 30))
        mask = Image.new("L", (2, 2), LABEL_IDS["Dog"])
        mask.putpixel((0, 0), LABEL_IDS["Cat"])
        result = segmented_input(image, mask, "Dog")
        self.assertEqual(result.getpixel((1, 1)), (10, 20, 30))
        self.assertEqual(result.getpixel((0, 0)), (0, 0, 0))
        self.assertIsNone(segmented_input(image, Image.new("L", (2, 2), 0), "Cat"))


if __name__ == "__main__":
    unittest.main()
