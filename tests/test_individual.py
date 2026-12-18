import unittest
from pathlib import Path

import tempfile

from cv_project.test_individual import NO_MATCH, choose, display_name, read_folder, write_results


class IndividualTests(unittest.TestCase):
    def test_display_name_strips_extension_underscores_and_numbering(self):
        self.assertEqual(display_name(Path("Atlantic_Puffin.jpg")), "Atlantic Puffin")
        self.assertEqual(display_name(Path("Atlantic_Puffin_2.PNG")), "Atlantic Puffin")
        self.assertEqual(display_name(Path("Shiba Inu (3).jpeg")), "Shiba Inu")

    def test_best_candidate_wins_only_above_the_threshold(self):
        scores = [("Puffin", 0.62), ("Tern", 0.40)]
        self.assertEqual(choose(scores, 0.5), "Puffin")
        self.assertEqual(choose(scores, 0.7), NO_MATCH)

    def test_folder_needs_exactly_one_anchor_and_a_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "anchor.jpg").write_bytes(b"x")
            with self.assertRaises(ValueError):
                read_folder(folder)                      # no candidate yet
            (folder / "Atlantic_Puffin.jpg").write_bytes(b"x")
            anchor, candidates = read_folder(folder)
            self.assertEqual((anchor.name, [c.name for c in candidates]), ("anchor.jpg", ["Atlantic_Puffin.jpg"]))

    def test_result_files_go_into_the_folder_that_holds_the_anchor(self):
        result = {"anchor": "anchor.jpg", "parent": "Bird", "confidence": 0.9, "variants": {"detected": {
            "description": "threshold 0.5", "note": None, "message": None, "ranking": [("Puffin", 0.8)], "skipped": [],
            "answer": "Puffin", "detail": "best similarity 0.8000 >= threshold 0.500"}}}
        with tempfile.TemporaryDirectory() as folder:
            used = write_results(result, Path(folder))
            self.assertEqual(used, Path(folder))
            self.assertTrue((Path(folder) / "result.txt").read_text(encoding="utf-8").startswith("Parent class: Bird"))


if __name__ == "__main__":
    unittest.main()
