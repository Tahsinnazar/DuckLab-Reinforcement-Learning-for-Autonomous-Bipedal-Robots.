from mjlab.managers import RewardTermCfg
from mjlab_microduck.tasks.microduck_standup_env_cfg import make_microduck_standup_env_cfg
from mjlab_microduck.tasks.microduck_velstand_env_cfg import make_microduck_velstand_env_cfg
from .metrics import inactivity, physical_success

def make_env(stage, play=False, treatment=True):
    walking = stage == 'Motion'
    cfg = (make_microduck_velstand_env_cfg if walking else make_microduck_standup_env_cfg)(play=play)
    if not walking:
        mix = {'Balance':(1.,0.,0.,0.), 'Rise':(0.,1.,0.,0.), 'Recovery':(.15,.35,.35,.15)}[stage]
        cfg.events['set_ground_state'].params.update(dict(zip(('standing_prob','sitting_prob','face_down_prob','face_up_prob'),mix)))
        cfg.curriculum.pop('ground_state_mix',None)
        # Prevent upstream reset-mixture curricula from overriding fixed starts.
        for key in list(cfg.curriculum):
            if 'ground' in key or 'reset' in key: cfg.curriculum.pop(key)
    if play:
        cfg.events.pop('push_robot',None)
    if treatment:
        cfg.rewards['v3_inactivity'] = RewardTermCfg(func=inactivity, weight=-.5, params={'walking':walking})
        cfg.rewards['v3_physical_success'] = RewardTermCfg(func=physical_success, weight=1., params={'walking':walking})
    return cfg
