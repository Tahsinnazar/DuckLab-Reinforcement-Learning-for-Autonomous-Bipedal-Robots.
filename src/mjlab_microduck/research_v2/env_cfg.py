from mjlab.managers import RewardTermCfg
from mjlab_microduck.tasks.microduck_standup_env_cfg import make_microduck_standup_env_cfg
from .rewards import stability, milestone

def make_env(stage, play=False):
    cfg = make_microduck_standup_env_cfg(play=play)
    cfg.episode_length_s = 10.
    mixes = {'Balance': (1.,0.,0.,0.), 'Rise': (0.,1.,0.,0.), 'Recovery': (.15,.35,.35,.15)}
    cfg.events['set_ground_state'].params.update(dict(zip(('standing_prob','sitting_prob','face_down_prob','face_up_prob'), mixes[stage])))
    cfg.curriculum.clear()
    cfg.events.pop('push_robot', None)
    cfg.rewards['action_rate_l2'].weight = -.05
    cfg.rewards['research_v2_stable'] = RewardTermCfg(func=stability, weight=2.)
    cfg.rewards['research_v2_success'] = RewardTermCfg(func=milestone, weight=4.)
    return cfg
