from __future__ import annotations

import contextlib
import random

import numpy as np
import torch


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str = 'auto') -> torch.device:
    if requested != 'auto':
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


@contextlib.contextmanager
def autocast_context(device: torch.device, enabled: bool = False):
    if enabled and device.type in {'cuda', 'mps'} and torch.amp.autocast_mode.is_autocast_available(device.type):
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            yield
    else:
        yield
