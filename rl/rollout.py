from __future__ import annotations

import torch


def greedy_rollout(env) -> None:
    while not env.done.all().item() and not env.dead_end.all().item():
        mask = env.action_mask()
        actions = mask.float().argmax(dim=1).long()
        env.step(actions)
