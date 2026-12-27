import torch
from mjlab_microduck.tasks import mdp
from mjlab_microduck import layout

def stable(env):
    d = env.scene['robot'].data
    pose = mdp.standing_success_bonus(env, target_height=.115, height_tol=.012,
        upright_threshold=.966, pose_tol=.35, joint_indices=list(layout.LEGS)).bool()
    speed = torch.linalg.vector_norm(d.root_link_lin_vel_w, dim=1)
    angular = torch.linalg.vector_norm(d.body_link_ang_vel_w[:,0,:], dim=1)
    return pose & (speed < .10) & (angular < 1.0)

def stability(env):
    return stable(env).float()

def milestone(env):
    ok = stable(env)
    reset = env.episode_length_buf <= 1
    if not hasattr(env, '_v2_timer'):
        env._v2_timer = torch.zeros_like(ok, dtype=torch.float32)
        env._v2_paid = torch.zeros_like(ok)
    env._v2_timer[reset] = 0
    env._v2_paid[reset] = False
    env._v2_timer[:] = torch.where(ok & ~reset, env._v2_timer + env.step_dt, 0.)
    new = (env._v2_timer >= 3.) & ~env._v2_paid
    env._v2_paid |= new
    return new.float() / env.step_dt
