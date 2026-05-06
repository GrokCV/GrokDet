#!/usr/bin/env python3
"""Batch health check for detection configs.

This script validates configs by running two stages:
1) Config.fromfile
2) build_detector(cfg.model)
Usage:
python tools/check_all_configs.py --progress-interval 100 --examples-per-group 10 --output-json work_dirs/config_health_report.json

Failures are grouped with a focus on missing modules/symbols to speed up
dependency and builder coverage fixes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mmengine.config import Config  # noqa: E402
from utils.builder import build_detector  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Batch check configs with Config.fromfile + build_detector')
    parser.add_argument(
        '--configs-root',
        default='configs',
        help='Root directory that contains config files.')
    parser.add_argument(
        '--include-base',
        action='store_true',
        help='Include configs under _base_ directories. Disabled by default.')
    parser.add_argument(
        '--limit',
        type=int,
        default=0,
        help='Only check first N configs after sorting. 0 means all.')
    parser.add_argument(
        '--progress-interval',
        type=int,
        default=50,
        help='Print progress every N configs.')
    parser.add_argument(
        '--examples-per-group',
        type=int,
        default=8,
        help='How many example configs to print for each grouped failure.')
    parser.add_argument(
        '--output-json',
        default='work_dirs/config_health_report.json',
        help='Path to write the JSON report.')
    parser.add_argument(
        '--strict',
        action='store_true',
        help='Return non-zero exit code when any failure is found.')
    return parser.parse_args()


def normalize_message(msg: str, max_len: int = 240) -> str:
    one_line = ' '.join((msg or '').strip().split())
    if len(one_line) <= max_len:
        return one_line
    return one_line[:max_len - 3] + '...'


def unwrap_exception(exc: BaseException) -> BaseException:
    current = exc
    visited = {id(current)}
    while True:
        nxt = current.__cause__ or current.__context__
        if nxt is None or id(nxt) in visited:
            return current
        visited.add(id(nxt))
        current = nxt


def classify_missing(root_exc: BaseException) -> Optional[str]:
    msg = normalize_message(str(root_exc), max_len=500)

    if isinstance(root_exc, ModuleNotFoundError):
        mod_name = getattr(root_exc, 'name', None)
        if mod_name:
            return f'python_module:{mod_name}'
        m = re.search(r"No module named ['\"]([^'\"]+)['\"]", msg)
        if m:
            return f'python_module:{m.group(1)}'
        return 'python_module:unknown'

    if isinstance(root_exc, ImportError):
        m = re.search(r'Failed to import "([^\"]+)" from candidates \[([^\]]*)\]', msg)
        if m:
            return f'symbol:{m.group(1)}'

        m = re.search(r"cannot import name ['\"]([^'\"]+)['\"] from ['\"]([^'\"]+)['\"]", msg)
        if m:
            return f'symbol:{m.group(1)}@{m.group(2)}'

        m = re.search(r"No module named ['\"]([^'\"]+)['\"]", msg)
        if m:
            return f'python_module:{m.group(1)}'

    if isinstance(root_exc, AttributeError):
        m = re.search(r"module ['\"]([^'\"]+)['\"] has no attribute ['\"]([^'\"]+)['\"]", msg)
        if m:
            return f'symbol:{m.group(2)}@{m.group(1)}'

    return None


def classify_exception(exc: BaseException) -> Tuple[str, str, BaseException]:
    root = unwrap_exception(exc)
    missing_key = classify_missing(root)
    if missing_key is not None:
        return 'missing_module', missing_key, root

    key = f'{type(root).__name__}:{normalize_message(str(root))}'
    return 'other_error', key, root


def collect_config_paths(configs_root: Path, include_base: bool) -> List[Path]:
    paths: List[Path] = []
    for cfg in configs_root.rglob('*.py'):
        if not include_base and '_base_' in cfg.parts:
            continue
        paths.append(cfg)
    return sorted(paths)


def relative_to_root(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except Exception:
        return path.as_posix()


def main() -> int:
    args = parse_args()
    configs_root = (PROJECT_ROOT / args.configs_root).resolve()
    if not configs_root.is_dir():
        print(f'[ERROR] configs root not found: {configs_root}')
        return 2

    config_paths = collect_config_paths(configs_root, args.include_base)
    if args.limit > 0:
        config_paths = config_paths[:args.limit]

    total = len(config_paths)
    print(f'[INFO] checking {total} config files under {relative_to_root(configs_root)}')

    stats = Counter()
    missing_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    other_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    failed_items: List[Dict[str, Any]] = []
    skipped_items: List[Dict[str, Any]] = []

    for idx, cfg_path in enumerate(config_paths, start=1):
        cfg_rel = relative_to_root(cfg_path)
        stats['checked'] += 1

        try:
            cfg = Config.fromfile(str(cfg_path))
        except Exception as exc:
            category, group_key, root = classify_exception(exc)
            item = {
                'config': cfg_rel,
                'stage': 'fromfile',
                'category': category,
                'group': group_key,
                'error_type': type(root).__name__,
                'error': normalize_message(str(root), max_len=1200),
                'traceback': ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            }
            failed_items.append(item)
            if category == 'missing_module':
                missing_groups[group_key].append(item)
            else:
                other_groups[group_key].append(item)
            stats['failed'] += 1
            stats['failed_fromfile'] += 1
            if args.progress_interval > 0 and idx % args.progress_interval == 0:
                print(f'[PROGRESS] {idx}/{total}, failed={stats["failed"]}, passed={stats["passed"]}')
            continue

        model_cfg = cfg.get('model', None)
        if model_cfg is None:
            stats['skipped_no_model'] += 1
            skipped_items.append({'config': cfg_rel, 'reason': 'model_not_defined'})
            if args.progress_interval > 0 and idx % args.progress_interval == 0:
                print(f'[PROGRESS] {idx}/{total}, failed={stats["failed"]}, passed={stats["passed"]}')
            continue

        try:
            _ = build_detector(model_cfg)
            stats['passed'] += 1
        except Exception as exc:
            category, group_key, root = classify_exception(exc)
            item = {
                'config': cfg_rel,
                'stage': 'build_detector',
                'category': category,
                'group': group_key,
                'error_type': type(root).__name__,
                'error': normalize_message(str(root), max_len=1200),
                'traceback': ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            }
            failed_items.append(item)
            if category == 'missing_module':
                missing_groups[group_key].append(item)
            else:
                other_groups[group_key].append(item)
            stats['failed'] += 1
            stats['failed_build_detector'] += 1

        if args.progress_interval > 0 and idx % args.progress_interval == 0:
            print(f'[PROGRESS] {idx}/{total}, failed={stats["failed"]}, passed={stats["passed"]}')

    print('\n=== Summary ===')
    print(f'total_checked: {stats["checked"]}')
    print(f'passed: {stats["passed"]}')
    print(f'failed: {stats["failed"]}')
    print(f'skipped_no_model: {stats["skipped_no_model"]}')
    print(f'failed_fromfile: {stats["failed_fromfile"]}')
    print(f'failed_build_detector: {stats["failed_build_detector"]}')

    if missing_groups:
        print('\n=== Missing Module/Symbol Groups ===')
        for group_key, items in sorted(missing_groups.items(), key=lambda kv: len(kv[1]), reverse=True):
            print(f'[{len(items)}] {group_key}')
            for sample in items[:args.examples_per_group]:
                print(f'  - {sample["config"]} ({sample["stage"]})')

    if other_groups:
        print('\n=== Other Error Groups ===')
        for group_key, items in sorted(other_groups.items(), key=lambda kv: len(kv[1]), reverse=True):
            print(f'[{len(items)}] {group_key}')
            for sample in items[:args.examples_per_group]:
                print(f'  - {sample["config"]} ({sample["stage"]})')

    report = {
        'project_root': str(PROJECT_ROOT),
        'configs_root': relative_to_root(configs_root),
        'args': {
            'include_base': args.include_base,
            'limit': args.limit,
            'progress_interval': args.progress_interval,
            'examples_per_group': args.examples_per_group,
            'output_json': args.output_json,
            'strict': args.strict,
        },
        'summary': dict(stats),
        'missing_groups': {
            k: [
                {
                    'config': i['config'],
                    'stage': i['stage'],
                    'error_type': i['error_type'],
                    'error': i['error'],
                }
                for i in v
            ]
            for k, v in missing_groups.items()
        },
        'other_groups': {
            k: [
                {
                    'config': i['config'],
                    'stage': i['stage'],
                    'error_type': i['error_type'],
                    'error': i['error'],
                }
                for i in v
            ]
            for k, v in other_groups.items()
        },
        'failed_items': failed_items,
        'skipped_items': skipped_items,
    }

    if args.output_json:
        output_path = (PROJECT_ROOT / args.output_json).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f'\n[INFO] report saved: {relative_to_root(output_path)}')

    if stats['failed'] > 0 and args.strict:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
