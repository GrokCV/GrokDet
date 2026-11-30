"""Format complete COCO runs and optional reference measurements as a Markdown table."""
import argparse
import json
from pathlib import Path

from eval_coco import CONFIGS, METRICS

MODEL_NAMES = {
    'faster_rcnn': 'Faster R-CNN',
    'retinanet': 'RetinaNet',
    'fcos': 'FCOS',
    'dino': 'DINO',
    'grounding_dino': 'Grounding DINO',
}


def read_object(path):
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    if not isinstance(record, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return record


def metric_values(values, source):
    if not isinstance(values, list) or len(values) != len(METRICS):
        raise ValueError(f'{source}: expected six AP values in order {", ".join(METRICS)}')
    for key, value in zip(METRICS, values):
        if type(value) not in (int, float) or not 0 <= value <= 100:
            raise ValueError(f'{source}: {key} must be a number between 0 and 100')
    return [round(value, 1) for value in values]


def read_references(path):
    references = read_object(path)
    for model, groups in references.items():
        if model not in MODEL_NAMES:
            raise ValueError(f'{path}: unknown model {model!r}')
        if not isinstance(groups, dict) or groups.keys() - {'mmdet', 'pytorch'}:
            raise ValueError(f'{path}: {model} must contain only mmdet or pytorch groups')
        for framework, values in groups.items():
            groups[framework] = metric_values(values, f'{path}: {model}.{framework}')
    return references


def read_results(paths):
    reports = {}
    for path in paths:
        record = read_object(path)
        model = record.get('model')
        if not isinstance(model, str) or model not in MODEL_NAMES:
            raise ValueError(f'{path}: unknown model {model!r}')
        if record.get('scope') != 'full' or record.get('image_count') != 5000:
            raise ValueError(f'{path}: expected a full 5000-image COCO evaluation')
        if model in reports or record.get('config') != CONFIGS[model]:
            raise ValueError(f'{path}: duplicate or incompatible result for {model}')
        metrics = record.get('metrics')
        if not isinstance(metrics, dict) or any(key not in metrics for key in METRICS):
            raise ValueError(f'{path}: metrics must include {", ".join(METRICS)}')
        reports[model] = metric_values([metrics[key] for key in METRICS], path)
    return reports


def formatted(values, baseline=None, missing=''):
    if values is None:
        return [missing] * len(METRICS)
    cells = []
    for i, value in enumerate(values):
        diff = round(value - baseline[i], 1) if baseline is not None else 0
        cells.append(f'{value:.1f}' + (f' ({diff:+.1f})' if diff else ''))
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, nargs='*', help='Full-run metrics.json files')
    parser.add_argument('--references', type=Path,
                        help='JSON mapping model IDs to optional mmdet and pytorch AP arrays')
    args = parser.parse_args()
    try:
        references = read_references(args.references) if args.references else {}
        reports = read_results(args.results)
    except ValueError as exc:
        parser.error(str(exc))
    columns = ['算法'] + [f'{label} {metric}' for label in ('MMDet', 'GrokDet PyTorch', 'GrokDet Jittor')
                         for metric in METRICS]
    print('| ' + ' | '.join(columns) + ' |')
    print('|' + '---|' * len(columns))
    for key, name in MODEL_NAMES.items():
        groups = references.get(key, {})
        baseline = groups.get('mmdet')
        cells = [name, *formatted(baseline), *formatted(groups.get('pytorch'), baseline),
                 *formatted(reports.get(key), baseline, missing='—')]
        print('| ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
