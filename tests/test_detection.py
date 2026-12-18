import unittest
from PIL import Image
from cv_project.detection import BirdDetector, crop_best_bird
from cv_project.detection_train import yolo_label


class FakeDetector(BirdDetector):
    def __init__(self, found):          # skip loading YOLO weights
        self.found = found

    def detect(self, image):
        return self.found


class DetectionTests(unittest.TestCase):
    def test_crop_uses_best_box_with_padding_and_clipping(self):
        image = Image.new("RGB", (40, 30))
        crop = crop_best_bird(image, FakeDetector(((25.0, 20.0, 40.0, 30.0), 0.8)))
        self.assertEqual(crop.size, (17, 11))

    def test_no_bird_gives_none(self):
        self.assertIsNone(crop_best_bird(Image.new("RGB", (40, 30)), FakeDetector(None)))

    def test_pixel_xyxy_becomes_normalised_centre_format(self):
        self.assertEqual(yolo_label((10, 20, 30, 60), 100, 200), "0 0.200000 0.200000 0.200000 0.200000")


if __name__ == "__main__":
    unittest.main()
