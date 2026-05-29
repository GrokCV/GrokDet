"""Log formatting compatible with MMEngine's LoggerHook expectations."""

import re
from typing import Dict, Optional


class SimpleLogProcessor:

    def __init__(self,
                 window_size: int,
                 by_epoch: bool,
                 mean_pattern: str = r'.*(loss|time|data_time|grad_norm).*'
                 ) -> None:
        self.window_size = window_size
        self.by_epoch = by_epoch
        self.mean_pattern = re.compile(mean_pattern)

    def _history_value(self,
                       name: str,
                       history_buffer,
                       window_size: Optional[int] = None) -> float:
        if self.mean_pattern.search(name) is None:
            return float(history_buffer.current())

        if window_size is None:
            window_size = self.window_size
        window = min(window_size, len(history_buffer.data[0]))
        if window <= 0:
            return float(history_buffer.current())
        return float(history_buffer.mean(window))

    def _collect_scalars(self,
                         runner,
                         mode: str,
                         mean_window_overrides: Optional[Dict[str, int]] = None
                         ) -> Dict[str, float]:
        prefix = f'{mode}/'
        tags = {}
        for key, history_buffer in runner.message_hub.log_scalars.items():
            if not key.startswith(prefix):
                continue
            tag_name = key[len(prefix):]
            mean_window_size = None
            if mean_window_overrides is not None:
                mean_window_size = mean_window_overrides.get(tag_name)
            tags[tag_name] = self._history_value(tag_name, history_buffer,
                                                 mean_window_size)

        eta = runner.message_hub.get_info('eta')
        if eta is not None:
            tags['eta'] = float(eta)
        return tags

    @staticmethod
    def _format_eta(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        secs = seconds % 60
        return f'{hours:02d}:{minutes:02d}:{secs:02d}'

    def _format_log(self, header: str, tags: Dict[str, float]) -> str:
        ordered_keys = ['lr', 'loss', 'loss_cls', 'loss_bbox', 'time', 'data_time']
        items = []

        for key in ordered_keys:
            if key in tags:
                value = tags.pop(key)
                if key.endswith('lr'):
                    items.append(f'{key}: {value:.4e}')
                else:
                    items.append(f'{key}: {value:.4f}')

        if 'eta' in tags:
            items.append(f'eta: {self._format_eta(tags.pop("eta"))}')

        for key in sorted(tags.keys()):
            value = tags[key]
            if key.endswith('lr'):
                items.append(f'{key}: {value:.4e}')
            else:
                items.append(f'{key}: {value:.4f}')

        return f'{header}  ' + '  '.join(items) if items else header

    def get_log_after_iter(self, runner, batch_idx: int, mode: str):
        tags = self._collect_scalars(runner, mode)
        log_tags = tags.copy()
        if mode == 'train':
            if self.by_epoch:
                header = (f'Epoch(train) [{runner.epoch + 1}]'
                          f'[{batch_idx + 1}/{len(runner.train_dataloader)}]')
            else:
                header = f'Iter(train) [{runner.iter + 1}/{runner.max_iters}]'
        elif mode == 'val':
            header = f'Val [{batch_idx + 1}/{len(runner.val_dataloader)}]'
            log_tags = self._filter_iter_log_tags(log_tags)
        else:
            header = f'Test [{batch_idx + 1}/{len(runner.test_dataloader)}]'
            log_tags = self._filter_iter_log_tags(log_tags)
        return tags, self._format_log(header, log_tags)

    @staticmethod
    def _filter_iter_log_tags(tags: Dict[str, float]) -> Dict[str, float]:
        return {
            key: value
            for key, value in tags.items()
            if key in ('time', 'data_time', 'eta') or key.startswith('loss')
        }

    def get_log_after_epoch(self,
                            runner,
                            num_iters: int,
                            mode: str,
                            with_non_scalar: bool = False):
        tags = self._collect_scalars(
            runner,
            mode,
            mean_window_overrides=dict(time=num_iters, data_time=num_iters))
        if mode == 'val':
            header = f'Val({mode}) [{num_iters}/{num_iters}]'
        elif mode == 'test':
            header = f'Test({mode}) [{num_iters}/{num_iters}]'
        else:
            header = f'Train({mode}) [{num_iters}/{num_iters}]'
        return tags, self._format_log(header, tags.copy())
