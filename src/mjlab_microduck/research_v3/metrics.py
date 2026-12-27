import torch

def measure(env, walking=False):
    d = env.scene['robot'].data
    z = d.root_link_pos_w[:,2] - env.scene.terrain.env_origins[:,2]
    q = d.root_link_quat_w
    tilt = torch.rad2deg(torch.acos((1-2*(q[:,1]**2+q[:,2]**2)).clamp(-1,1)))
    speed = d.root_link_lin_vel_w.norm(dim=-1)
    joint_speed = d.joint_vel.abs().mean(dim=-1)
    feet = env.scene.sensors['feet_ground_contact'].data.found.reshape(z.shape[0],2,-1).any(-1)
    upright = (z >= .105) & (tilt <= 20)
    stable = upright & feet.all(-1) & (speed < .08) & (joint_speed < 1.)
    if walking:
        cmd = env.command_manager.get_command('twist')
        moving = cmd[:,:2].norm(dim=-1) > .08
        turning = cmd[:,2].abs() > .15
        error = (d.root_link_lin_vel_b[:,:2]-cmd[:,:2]).norm(dim=-1)
        yaw_error = (d.root_link_ang_vel_b[:,2]-cmd[:,2]).abs()
        success = torch.where(moving | turning, upright & (error < .12) & (yaw_error < .35), stable)
    else:
        success = stable
    inactive = (~success) & (speed < .025) & (joint_speed < .35)
    return {'success':success.float(), 'ali':inactive.float(), 'height':z, 'tilt':tilt, 'speed':speed, 'joint_speed':joint_speed}

def inactivity(env, walking=False):
    return measure(env, walking)['ali']

def physical_success(env, walking=False):
    return measure(env, walking)['success']
