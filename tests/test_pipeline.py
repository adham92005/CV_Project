import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from cv_project import test_pipeline as pipeline
from cv_project.preprocessing import LABEL_IDS


class StubClassifier:
    def predict_image(self, image):
        return {"Bird": 0.0, "Cat": 0.0, "Dog": 1.0}


class StubSegmenter:
    def predict(self, image):
        return Image.new("L", image.size, LABEL_IDS["Dog"])


class StubBreed:
    def predict(self, image, parent, top=3):
        return [("pug", 0.9)]


MODELS = SimpleNamespace(classifier=StubClassifier(), segmenter=StubSegmenter(),
                         breeds={"original": StubBreed(), "segmented": StubBreed()})


def make_image(path: Path) -> Path:
    Image.new("RGB", (40, 30), (120, 90, 60)).save(path)
    return path


class PipelineHelperTests(unittest.TestCase):
    def test_output_names_follow_the_input_stem_and_stay_unique(self):
        out = Path("out")
        stems = pipeline.output_stems([Path("a.jpg"), Path("b.png")], out)
        self.assertEqual(stems[Path("a.jpg")], out / "a")
        clash = pipeline.output_stems([Path("c.jpg"), Path("c.PNG")], out)
        self.assertEqual(set(clash.values()), {out / "c_jpg", out / "c_png"})
        beside = pipeline.output_stems([Path("x/a.jpg"), Path("y/a.jpg")])      # same name, different folders: no clash
        self.assertEqual(set(beside.values()), {Path("x/a"), Path("y/a")})

    def test_top_name_is_the_first_ranked_label(self):
        self.assertEqual(pipeline.top_name([("Pug", 0.9), ("Beagle", 0.05)]), "Pug")

    def test_generated_pictures_are_never_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in ("a.jpg", "a_detection.png", "a_segmentation.png", "b.PNG", "c_Segmentation.jpg"):
                make_image(folder / name)
            files, skipped = pipeline.find_images(folder)
            self.assertEqual([f.name for f in files], ["a.jpg", "b.PNG"])
            self.assertEqual(len(skipped), 3)
            self.assertEqual(pipeline.find_images(folder / "a.jpg")[0], [folder / "a.jpg"])      # a single image works too

    def test_txt_is_written_next_to_the_image_and_a_second_run_ignores_its_own_pictures(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            image = make_image(folder / "my.photo.jpg")
            original = image.read_bytes()
            for run in (1, 2):
                files, _ = pipeline.find_images(folder)
                self.assertEqual(files, [image], f"run {run} must only see the original")
                result = pipeline.run_one(image, pipeline.output_stems(files)[image], MODELS, pipeline.Timer())
                self.assertEqual(result.stem.parent, folder)
            txt = folder / "my.photo.txt"                      # a dotted name keeps its dot
            self.assertEqual(txt.read_text(encoding="utf-8").splitlines(), ["Dog", "original: pug, segmented: pug"])
            self.assertTrue((folder / "my.photo_segmentation.png").is_file())
            self.assertEqual(image.read_bytes(), original)    # the original is untouched
            self.assertTrue(any("replacing" in note for note in result.notes))      # second run says it replaced a.txt

    def test_output_option_moves_all_files_and_unwritable_folder_falls_back(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as elsewhere:
            folder, elsewhere = Path(folder), Path(elsewhere)
            image = make_image(folder / "a.jpg")
            pipeline.run_one(image, pipeline.output_stems([image], elsewhere)[image], MODELS, pipeline.Timer(), elsewhere)
            self.assertTrue((elsewhere / "a.txt").is_file() and (elsewhere / "a_segmentation.png").is_file())
            self.assertFalse((folder / "a.txt").exists())
            with mock.patch.object(pipeline, "is_writable", side_effect=lambda f: f != folder):
                result = pipeline.run_one(image, folder / "a", MODELS, pipeline.Timer(), elsewhere / "fallback")
            self.assertEqual(result.stem.parent, elsewhere / "fallback")
            self.assertTrue((elsewhere / "fallback" / "a.txt").is_file())
            self.assertTrue(any("cannot write" in note for note in result.notes))

    def test_a_broken_image_becomes_an_error_note_instead_of_an_exception(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.jpg"
            bad.write_bytes(b"not an image")
            result = pipeline.run_one(bad, Path(folder) / "bad", MODELS, pipeline.Timer())
            self.assertEqual(result.parent, "ERROR")
            self.assertIsNotNone(result.error)
            self.assertEqual((Path(folder) / "bad.txt").read_text(encoding="utf-8").splitlines()[0], "ERROR")


if __name__ == "__main__":
    unittest.main()
