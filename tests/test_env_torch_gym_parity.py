import pytest

from envs.factory import EnvConfig, make_torch_env


def test_torch_env_fixed_actions():
    env = make_torch_env(EnvConfig(n_max=8, batch_size=1))
    env.reset(4, seed=0)
    env.step(__import__('torch').tensor([0]))
    obs = env.observe()
    assert obs.A[0, 0].item() == 0


def test_gym_import_or_skip():
    pytest.importorskip('gymnasium')
    from envs.factory import make_gym_env
    gym_env = make_gym_env(EnvConfig(n_max=8), n=4, seed=0)
    obs, _ = gym_env.reset(seed=0)
    assert obs['action_mask'][:4].all()
