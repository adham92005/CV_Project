"""Run the later stages using the parent class already predicted by the GUI."""

from .few_shot import INPUTS, SubclassRecognizer
from .segmentation import CHECKPOINT as B0_CHECKPOINT, COLORS, AnimalSegmenter, foreground_image


class RecognitionStages:
    def __init__(self, classifier, segmentation_checkpoint=B0_CHECKPOINT):
        self.segmenter = AnimalSegmenter(segmentation_checkpoint, classifier.device)
        self.recognizer = SubclassRecognizer(classifier.device, classifier=classifier)
        if self.recognizer.segmenter_path.resolve() == segmentation_checkpoint.resolve():
            self.recognizer.segmenter = self.segmenter

    def analyze(self, image, parent):
        mask = self.segmenter.predict(image)
        foreground = foreground_image(image, mask, parent)
        rankings = {variant: self.recognizer.predict(image, parent, variant) for variant in INPUTS[parent]
                    if self.recognizer.source_for(parent, variant) is not None}
        mask.putpalette(COLORS.flatten().tolist())
        return mask.convert("RGB"), foreground, rankings
