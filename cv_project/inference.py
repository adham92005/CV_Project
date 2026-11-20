"""Run the later stages using the parent class already predicted by the GUI."""

from .checkpoints import load_checkpoint
from .few_shot import CHECKPOINT, INPUTS, rank_subclasses
from .segmentation import COLORS, LABEL_IDS, AnimalSegmenter, foreground_image


class RecognitionStages:
    def __init__(self, classifier):
        self.classifier = classifier
        self.segmenter = AnimalSegmenter(device=classifier.device)
        self.experiments = load_checkpoint(CHECKPOINT)["experiments"]

    def analyze(self, image, parent):
        mask = self.segmenter.predict(image)
        foreground = foreground_image(image, mask, parent)
        has_foreground = bool(mask.histogram()[LABEL_IDS[parent]])
        rankings = {}
        for variant in INPUTS[parent]:
            if variant == "segmented" and not has_foreground:
                rankings[variant] = []
                continue
            source = image if variant == "original" else foreground
            feature = self.classifier.embed(source)
            rankings[variant] = rank_subclasses(feature, self.experiments[f"{parent}/{variant}"], self.classifier.device)
        mask.putpalette(COLORS.flatten().tolist())
        return mask.convert("RGB"), foreground, rankings
