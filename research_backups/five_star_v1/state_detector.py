import torch

def detect(env):
    d = env.scene['robot'].data
    z = d.root_link_pos_w[:,2] - env.scene.terrain.env_origins[:,2]
    q = d.root_link_quat_w
    v = d.root_link_lin_vel_w
    tilt = torch.rad2deg(torch.acos((1-2*(q[:,1]**2+q[:,2]**2)).clamp(-1,1)))
    speed = torch.linalg.vector_norm(v,dim=1)
    valid = torch.isfinite(z) & torch.isfinite(q).all(1) & torch.isfinite(v).all(1)
    return torch.stack(((z-.06).abs()<=.015, (z>=.08)&(v[:,2]>.01), z>=.10, (z-.115).abs()<=.01),1) & torch.stack(((tilt<=35)&(speed<=.1), tilt<=45, tilt<=30, (tilt<=15)&(speed<=.1)),1) & valid[:,None]
