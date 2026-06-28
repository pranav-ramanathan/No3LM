from __future__ import annotations

import numpy as np
import torch

from envs.factory import EnvConfig
from envs.torch_env import NoThreeLMTorchEnv

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:  # pragma: no cover
    gym = None
    spaces = None


class NoThreeLMGymEnv(gym.Env if gym is not None else object):
    metadata = {'render_modes': []}

    def __init__(self, config: EnvConfig, n: int, seed: int | None = None):
        if gym is None:
            raise ImportError('gymnasium is required for NoThreeLMGymEnv')
        self.config = config
        self.n = n
        self.env = NoThreeLMTorchEnv(config.n_max, batch_size=1, mask_mode=config.mask_mode, device='cpu')
        self.action_space = spaces.Discrete(config.n_max)
        self.observation_space = spaces.Dict({
            'A': spaces.Box(low=-1, high=config.n_max, shape=(config.n_max,), dtype=np.int64),
            'B': spaces.Box(low=-1, high=config.n_max, shape=(config.n_max,), dtype=np.int64),
            'phase': spaces.Discrete(2),
            'row': spaces.Discrete(config.n_max),
            'n': spaces.Discrete(config.n_max + 1),
            'action_mask': spaces.MultiBinary(config.n_max),
        })
        self.reset(seed=seed)

    def _obs(self):
        obs = self.env.observe()
        return {
            'A': obs.A[0].cpu().numpy(),
            'B': obs.B[0].cpu().numpy(),
            'phase': int(obs.phase[0].item()),
            'row': int(obs.row[0].item()),
            'n': int(obs.n[0].item()),
            'action_mask': obs.action_mask[0].cpu().numpy().astype(np.int8),
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.env.reset(self.n, seed=seed)
        return self._obs(), {}

    def step(self, action):
        result = self.env.step(torch.tensor([action], dtype=torch.long))
        terminated = bool(result.done[0].item() or result.dead_end[0].item())
        return self._obs(), float(result.reward[0].item()), terminated, False, {}

    def action_masks(self):
        return self.env.action_mask()[0].cpu().numpy()
