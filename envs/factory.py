from __future__ import annotations

from dataclasses import dataclass, field

from envs.torch_env import NoThreeLMTorchEnv


@dataclass(frozen=True)
class EnvConfig:
    n_max: int = 128
    n_values: list[int] = field(default_factory=lambda: [10])
    mask_mode: str = 'permutation_collinearity'
    device: str = 'cpu'
    batch_size: int = 1
    seed: int = 0


def make_torch_env(config: EnvConfig) -> NoThreeLMTorchEnv:
    return NoThreeLMTorchEnv(
        n_max=config.n_max,
        batch_size=config.batch_size,
        mask_mode=config.mask_mode,
        device=config.device,
    )


def make_gym_env(config: EnvConfig, n: int, seed: int | None = None):
    from envs.gym_env import NoThreeLMGymEnv
    return NoThreeLMGymEnv(config=config, n=n, seed=seed)
