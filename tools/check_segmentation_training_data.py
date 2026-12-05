"""Compare all transformed images and annotations between the two training backends."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def data(value):
    if hasattr(value, 'tensor'):
        value = value.tensor
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    return value.numpy() if hasattr(value, 'numpy') else np.asarray(value)


def digest(value):
    value = np.ascontiguousarray(data(value))
    return dict(shape=list(value.shape), sha256=hashlib.sha256(value.tobytes()).hexdigest())


def main():
    from mmengine.config import Config
    from utils.builder import build_dataset
    import backends
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['export', 'check'])
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    result = {}
    for name in ('yolact', 'mask_rcnn', 'panoptic_fpn'):
        config = Config.fromfile(f'configs/experiments/{backends.NAME}/{name}_train_smoke.py')
        dataset = build_dataset(config.train_dataloader.dataset)
        records = []
        for index in range(len(dataset)):
            sample = dataset[index]
            meta = sample['data_samples']
            row = dict(image_id=int(meta.img_id), input=digest(sample['inputs']),
                       bboxes=digest(meta.gt_instances.bboxes), labels=digest(meta.gt_instances.labels),
                       masks=digest(meta.gt_instances.masks.to_ndarray()),
                       image_shape=list(meta.img_shape), scale_factor=list(meta.scale_factor))
            assert row['masks']['shape'][1:] == row['image_shape'][:2]
            if 'gt_sem_seg' in meta:
                row['semantic'] = digest(meta.gt_sem_seg.sem_seg)
                assert row['semantic']['shape'][1:] == row['image_shape'][:2]
            records.append(row)
        result[name] = records
    if args.mode == 'export':
        args.reference.write_text(json.dumps(result, indent=2))
        print('TRANSFORM_REFERENCES_EXPORTED')
    else:
        expected = json.loads(args.reference.read_text())
        differences = {name: [dict(index=index, image_id=row['image_id'],
                                    fields={key: dict(actual=row[key], expected=reference.get(key))
                                            for key in row if row[key] != reference.get(key)})
                              for index, (row, reference) in enumerate(zip(records, expected[name]))
                              if row != reference]
                       for name, records in result.items()}
        args.reference.with_suffix('.differences.json').write_text(json.dumps(differences, indent=2))
        assert result == expected, 'Transformed images, boxes, labels, masks or semantic maps differ'
        args.reference.with_suffix('.comparison.json').write_text(json.dumps(
            dict(passed=True, images={name: len(rows) for name, rows in result.items()},
                 fields=['input', 'bboxes', 'labels', 'masks', 'image_shape', 'scale_factor', 'semantic']), indent=2))
        print('TRAINING_DATA_MATCHES_PYTORCH', {name: len(rows) for name, rows in result.items()})


if __name__ == '__main__':
    main()
