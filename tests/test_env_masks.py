from envs.factory import EnvConfig, make_torch_env


def test_env_mask_shapes():
    env = make_torch_env(EnvConfig(n_max=8, batch_size=2, n_values=[4]))
    env.reset(4, seed=0)
    mask = env.action_mask()
    assert tuple(mask.shape) == (2, 8)
    assert mask[:, :4].all()
    assert not mask[:, 4:].any()
