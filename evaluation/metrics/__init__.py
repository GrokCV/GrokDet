# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.utils.package_utils import load_lazy_export

# Explicit exports keep optional metric dependencies local to their users.
_MODULES = {
    'BaseVideoMetric': 'base_video_metric',
    'COCOCaptionMetric': 'coco_caption_metric',
    'CityScapesMetric': 'cityscapes_metric',
    'CocoMetric': 'coco_metric',
    'CocoOccludedSeparatedMetric': 'coco_occluded_metric',
    'CocoPanopticMetric': 'coco_panoptic_metric',
    'CocoVideoMetric': 'coco_video_metric',
    'CrowdHumanMetric': 'crowdhuman_metric',
    'DODCocoMetric': 'dod_metric',
    'DumpDetResults': 'dump_det_results',
    'DumpODVGResults': 'dump_odvg_results',
    'DumpProposals': 'dump_proposals_metric',
    'Flickr30kMetric': 'flickr30k_metric',
    'LVISMetric': 'lvis_metric',
    'MOTChallengeMetric': 'mot_challenge_metric',
    'OVCocoMetric': 'ov_coco_metric',
    'OpenImagesMetric': 'openimages_metric',
    'ReIDMetrics': 'reid_metric',
    'RefExpMetric': 'refexp_metric',
    'RefSegMetric': 'refseg_metric',
    'SemSegMetric': 'semseg_metric',
    'SegmentationSmokeMetric': 'segmentation_smoke_metric',
    'VOCMetric': 'voc_metric',
    'YouTubeVISMetric': 'youtube_vis_metric',
    'gRefCOCOMetric': 'grefcoco_metric',
}

__all__ = list(_MODULES)


def __getattr__(name):
    return load_lazy_export(name, _MODULES, globals())
