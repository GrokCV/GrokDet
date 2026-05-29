"""Checkpoint state helpers for the lightweight runtime."""

from typing import List, Optional


def scheduler_state_dict(schedulers) -> Optional[List[dict]]:
    if not schedulers:
        return None
    return [scheduler.state_dict() for scheduler in schedulers]


def load_scheduler_state_dict(schedulers, state_dict, checkpoint_path):
    if not schedulers or state_dict is None:
        return

    if not isinstance(state_dict, list):
        raise RuntimeError(
            'Unsupported scheduler state format in checkpoint '
            f'{checkpoint_path}. Expected a list of MMEngine scheduler '
            f'states, but got {type(state_dict)}. '
            'Legacy checkpoints saved by the handwritten scheduler manager '
            'need to be resumed without scheduler state or regenerated.')

    if len(schedulers) != len(state_dict):
        raise RuntimeError(
            'Mismatch between current param schedulers and checkpoint state: '
            f'{len(schedulers)} schedulers in code, {len(state_dict)} '
            f'states in {checkpoint_path}.')

    for scheduler, scheduler_state in zip(schedulers, state_dict):
        scheduler.load_state_dict(scheduler_state)
