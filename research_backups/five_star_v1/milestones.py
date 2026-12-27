import torch
from .config import CONFIG
from .state_detector import detect

def milestone_reward(env):
    conditions = detect(env)
    dt = env.step_dt
    reset = env.episode_length_buf <= 1
    if not hasattr(env, '_research_stars'):
        env._research_stars = (torch.zeros_like(conditions), torch.zeros_like(conditions, dtype=torch.float32))
    achieved, timers = env._research_stars
    achieved[reset] = conditions[reset]
    timers[reset] = 0
    timers[:] = torch.where(conditions, timers + dt, 0.)
    ready = conditions.clone()
    ready[:,0] &= timers[:,0] >= CONFIG.sitting_duration
    ready[:,3] &= timers[:,3] >= CONFIG.standing_duration
    new = ready & ~achieved & ~reset[:,None]
    achieved |= new
    return (new * torch.as_tensor(CONFIG.bonuses, device=conditions.device)).sum(1) / dt
