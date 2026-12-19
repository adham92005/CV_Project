"""Everything after Stage 1, shared by the GUI, test_pipeline.py and test_individual.py."""
from argparse import Namespace
from pathlib import Path

from .breed import BreedClassifier, default_checkpoint as breed_checkpoint, segmented_input as segmented_breed_input
from .classifier import CHECKPOINT as CLASSIFIER_CHECKPOINT
from .data import SEGMENTER_CHECKPOINT
from .detection import WEIGHTS as DETECTOR_WEIGHTS, BirdDetector
from .few_shot import BirdRecognizer, default_checkpoint as bird_checkpoint, detected_input_from_box, segmented_input
from .segmentation import COLORS, AnimalSegmenter, foreground_image


def default_paths(bird_init: str = "scratch") -> Namespace:
    """Where each trained model lives. The command-line scripts always call this without an argument, so they load the
    REQUIRED from-scratch bird models; only the GUI selector passes "finetuned" (the extra experiment)."""
    return Namespace(classifier=CLASSIFIER_CHECKPOINT, segmenter=SEGMENTER_CHECKPOINT, detector=DETECTOR_WEIGHTS,
                     bird_a=bird_checkpoint("detected", bird_init), bird_b=bird_checkpoint("segmented", bird_init),
                     breed_a=breed_checkpoint("original"), breed_b=breed_checkpoint("segmented"))


def variant_inputs(image, parent: str, mask, found=None) -> dict:
    """The image each model variant sees (None = it could not be prepared).
    Bird: A = detector crop (`found` is the detector's ((x1, y1, x2, y2), score) or None), B = segmented bird.
    Cat/Dog: A = the original image, B = the segmented animal. Training used exactly these inputs."""
    if parent == "Bird":
        return {"detected": None if found is None else detected_input_from_box(image, found[0]),
                "segmented": segmented_input(image, mask)}
    return {"original": image, "segmented": segmented_breed_input(image, mask, parent)}


class RecognitionStages:
    """Segmenter, bird detector and the trained recognition models. Models whose checkpoint is missing are skipped."""

    def __init__(self, classifier, paths: Namespace | None = None) -> None:
        paths = paths or default_paths()
        self.classifier, self.device, self.paths = classifier, classifier.device, paths
        self.segmenter = AnimalSegmenter(paths.segmenter, self.device)
        self._detector = None                                   # YOLO is only loaded when a bird needs it
        self.load_bird_models(paths)
        self.breeds = {variant: BreedClassifier(path, self.device)           # cat/dog model A ("original") and B
                       for variant, path in (("original", paths.breed_a), ("segmented", paths.breed_b)) if Path(path).is_file()}

    def load_bird_models(self, paths: Namespace) -> None:
        """(Re)loads ONLY the two bird recognisers (A = detected, B = segmented); every other stage stays loaded."""
        self.paths = paths
        self.recognizers = {variant: BirdRecognizer(path, self.device)
                            for variant, path in (("detected", paths.bird_a), ("segmented", paths.bird_b)) if Path(path).is_file()}

    @property
    def detector(self) -> BirdDetector:
        self._detector = self._detector or BirdDetector(self.device, self.paths.detector)
        return self._detector

    def analyze(self, image, parent: str):
        """(colour mask, foreground of the parent class, {variant: ranked (name, score) list}) for the GUI."""
        mask = self.segmenter.predict(image)
        found = self.detector.detect(image) if parent == "Bird" and "detected" in self.recognizers else None
        inputs = variant_inputs(image, parent, mask, found)
        models = self.recognizers if parent == "Bird" else self.breeds
        rankings = {}
        for variant, model in models.items():
            prepared = inputs[variant]
            if prepared is None:
                rankings[variant] = []
            else:
                rankings[variant] = model.rank(prepared) if parent == "Bird" else model.predict(prepared, parent)
        foreground = foreground_image(image, mask, parent)
        mask.putpalette(COLORS.flatten().tolist())
        return mask.convert("RGB"), foreground, rankings
