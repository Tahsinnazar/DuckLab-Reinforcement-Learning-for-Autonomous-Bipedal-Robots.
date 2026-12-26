"""Step helpers that keep terminal physics visible to research metrics.

mjlab's default ``auto_reset=True`` rewrites done environments before
``step()`` returns. Measuring standing or recovery on that post-reset state
would either hide a successful stand (standup resets to sit) or count a
reset-to-stand as success. Research train/eval therefore disable auto-reset,
record metrics on the terminal state, then reset done environments.
"""

from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnv


def disable_auto_reset(env: ManagerBasedRlEnv) -> None:
    env.cfg.auto_reset = False


def reset_done_envs(env: ManagerBasedRlEnv, dones: torch.Tensor) -> None:
    done = dones.bool().view(-1)
    if not done.any():
        return
    env_ids = done.nonzero(as_tuple=False).squeeze(-1)
    env.reset(env_ids=env_ids)
