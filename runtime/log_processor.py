"""Log formatting compatible with MMEngine's LoggerHook expectations."""

from typing import Dict


class SimpleLogProcessor:

    def __init__(self, window_size: int, by_epoch: bool) -> None:
        self.window_size = window_size
        self.by_epoch = by_epoch

    def _history_value(self, history_buffer) -> float:
        window = min(self.window_size, len(history_buffer.data[0]))
        if window <= 0:
            return float(history_buffer.current())
        return float(history_buffer.mean(window))

    def _collect_scalars(self, runner, mode: str) -> Dict[str, float]:
        prefix = f'{mode}/'
        tags = {}
        for key, history_buffer in runner.message_hub.log_scalars.items():
            if not key.startswith(prefix):
                continue
            tag_name = key[len(prefix):]
            tags[tag_name] = self._history_value(history_buffer)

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
                if key == 'eta':
                    items.append(f'eta: {self._format_eta(value)}')
                else:
                    items.append(f'{key}: {value:.4f}')

        if 'eta' in tags:
            items.append(f'eta: {self._format_eta(tags.pop("eta"))}')

        for key in sorted(tags.keys()):
            value = tags[key]
            items.append(f'{key}: {value:.4f}')

        return f'{header}  ' + '  '.join(items) if items else header

    def get_log_after_iter(self, runner, batch_idx: int, mode: str):
        tags = self._collect_scalars(runner, mode)
        if mode == 'train':
            if self.by_epoch:
                header = (f'Epoch(train) [{runner.epoch + 1}]'
                          f'[{batch_idx + 1}/{len(runner.train_dataloader)}]')
            else:
                header = f'Iter(train) [{runner.iter + 1}/{runner.max_iters}]'
        elif mode == 'val':
            header = f'Val [{batch_idx + 1}/{len(runner.val_dataloader)}]'
        else:
            header = f'Test [{batch_idx + 1}/{len(runner.test_dataloader)}]'
        return tags, self._format_log(header, tags.copy())

    def get_log_after_epoch(self,
                            runner,
                            num_iters: int,
                            mode: str,
                            with_non_scalar: bool = False):
        tags = self._collect_scalars(runner, mode)
        if mode == 'val':
            header = f'Val({mode}) [{num_iters}/{num_iters}]'
        elif mode == 'test':
            header = f'Test({mode}) [{num_iters}/{num_iters}]'
        else:
            header = f'Train({mode}) [{num_iters}/{num_iters}]'
        return tags, self._format_log(header, tags.copy())
