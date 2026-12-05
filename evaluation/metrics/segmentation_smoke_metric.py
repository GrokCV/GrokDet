"""Count prediction outputs for an engineering smoke test, without measuring AP/PQ."""
from mmengine.evaluator import BaseMetric


class SegmentationSmokeMetric(BaseMetric):
    default_prefix = 'smoke'

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            self.results.append(dict(image_id=int(sample['img_id'])))

    def compute_metrics(self, results):
        return dict(images=len(results))
