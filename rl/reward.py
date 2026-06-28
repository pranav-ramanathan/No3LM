from __future__ import annotations


def terminal_reward(*, valid: bool, completed: bool, prefix_len: int, target_len: int, novel: bool = False, duplicate: bool = False) -> float:
    if valid:
        reward = 1.0
    elif completed:
        reward = 0.1
    else:
        reward = 0.4 * prefix_len / max(target_len, 1)
    if novel and valid:
        reward += 0.1
    if duplicate:
        reward -= 0.2
    return reward
