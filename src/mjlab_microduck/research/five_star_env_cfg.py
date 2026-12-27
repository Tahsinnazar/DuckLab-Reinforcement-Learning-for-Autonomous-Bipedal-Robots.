from mjlab.managers import RewardTermCfg
from mjlab_microduck.tasks.microduck_standup_env_cfg import make_microduck_standup_env_cfg
from .rewards import milestone_reward

def make_five_star_env_cfg(play=False):
    cfg = make_microduck_standup_env_cfg(play=play)
    cfg.rewards['research_milestones'] = RewardTermCfg(func=milestone_reward, weight=1.0)
    return cfg
