# Reward system analysis

All original terms below are computed by mjlab as
`raw * weight * dt` with `dt = 0.02` (`reward_manager.py:116-125`).
Logged `Episode_Reward/*` values already include the weight and `dt`.
A self-negating penalty that already returns \(\le 0\) must keep a
**positive** weight; a cost that returns \(\ge 0\) must keep a **negative**
weight.

## Velocity / VelStand locomotion stack

Inherited from `make_microduck_velocity_env_cfg` and the mjlab velocity
template, then overridden:

| Term | Typical weight | Sign convention | Role |
|---|---|---|---|
| `track_linear_velocity` | +2.0 | Gaussian tracking | commanded xy velocity |
| `track_angular_velocity` | +2.0 | Gaussian tracking | commanded yaw rate |
| `upright` | +2.0 | Gaussian on tilt | standing height / orientation |
| `pose` | +1.0 | posture Gaussians | HOME-relative joints; tighter when standing |
| `body_ang_vel` | −0.05 | cost \(\ge 0\) | motion blocker, kept light |
| `angular_momentum` | −0.02 | cost \(\ge 0\) | motion blocker |
| `dof_pos_limits` | −1.0 | cost \(\ge 0\) | joint-limit proximity |
| `action_rate_l2` | −0.1 → curriculum | cost \(\ge 0\) | action smoothness |
| `air_time` | +3.0 | gait window | swing timing; VelStand zeros it while fallen |
| `foot_clearance` | −2.0 | cost | swing height |
| `foot_swing_height` | −0.25 | cost | swing peak |
| `foot_slip` | −0.1 | cost | stance slip |
| `self_collisions` | −1.0 | cost | trunk/leg self-contact |
| `head_pose_tracking` | +2.0 | Gaussian | commanded head pose |
| `body_pose_tracking` | +2.0 on VelStand | tracking | standing-gated body pose |
| `head_pose_bias` | 0 then curriculum | L1 on EMA | DC head droop only |
| `mouth_tracking` | added by `add_mouth_command` | tracking | mouth command |

Velocity command tracking stds on Microduck: linear `sqrt(0.1)`, yaw
`sqrt(0.5)` (`microduck_velocity_env_cfg.py:351-354`). Upright std
`sqrt(0.05)` (`:310`).

There is no explicit energy / torque-magnitude reward in the velocity stack.
Smoothness is action-rate and, on VelStand, torque-rate.

## VelStand recovery layer

| Term | Weight | Formula / gate | Notes |
|---|---|---|---|
| `upright_progress` | +5.0 | \(\Delta\cos\theta\) | holds pay 0; falls charged |
| `height_progress` | +30.0 | \(\Delta\min(z, 0.115)\) | ceiling at stand height |
| `com_upward_velocity` | 0 → +2.0 at iter 1200 | \(\mathrm{clip}(v_z,0,v_{\max})\) while fallen | gated on tilt > 40° |
| `joint_torque_rate_l2` | −0.002 | torque change | ×0.1 while fallen |
| `action_rate_l2` | inherited | action change | ×0.1 while fallen |
| `servo_impact` | −0.02 × ramp | force above 2 N on housings | protective fall |
| `head_impact` | −0.01 × ramp | force above 15 N | |
| `trunk_impact` | −0.01 × ramp | force above 20 N | |
| `servo_acc_spike` | −1e-3 × ramp | joint acc above 300 | |
| `servo_stall` | −0.05 × ramp | stall detector | |
| `gentle_rise` | +0.005 × ramp | function returns \(-\lvert a_z\rvert\) | positive weight required |
| `fallen_tax` | 0 → −0.5 at iter 1200 | 1 while fallen, hysteresis release | |
| `recovery_success` | 0 → +10 at iter 1200 | one-shot fallen→up | `up_z=0.09`, tilt < 25° |

Fallen gate for **rewards** is tilt-only (`REWARD_GATE_TILT_DEG = 40`).
The **termination** gate is `z < 0.08` OR tilt > 40°. Sitting at z ≈ 0.07
is recycled by termination even if the tilt reward gate is closed.

Height targets: StandUp `STAND_Z = 0.115` m, measured at HOME
(`microduck_standup_env_cfg.py:89-94`). STAND keyframe trunk z in
`scene_walk.xml` is 0.12 m. VelStand comments report a settled stand near
0.117 m and a wobbling upright envelope of 0.084–0.096 m (`:285-292`).

## StandUp stack

StandUp deletes walking terms and installs a single pose target from t=0
(`microduck_standup_env_cfg.py:213-453`):

| Term | Weight | Target |
|---|---|---|
| `pose_stand_legs` | +2.0 | HOME legs, std 0.5 |
| `pose_stand_l1` | +1.25 | L1 to HOME legs |
| `height_stand` | +1.0 | Gaussian z=0.115, std 0.04 |
| `height_stand_sharp` | +1.0 | Gaussian z=0.115, std 0.015 |
| `height_stand_l1` | +7.5 | L1 height; sitting must be net costly |
| `com_upward_velocity` | +0.75 | rise while z < 0.125 |
| `gentle_rise` | +0.005 | \(-\lvert a_z\rvert\) |
| `upright_linear` | +1.5 | \(\cos\theta\) |
| `upright_sharp` | +1.5 | gated Gaussian |
| `standing_composite` | +3.75 | product of broad Gaussians |
| `head_pose_tracking` | +0.75 | |
| `action_rate_l2` | −0.1 | |
| `body_ang_vel` | −0.05 | |
| `angular_momentum` | −0.02 | |
| `self_collisions` | −1.0 | |
| `arrival_damping` | 0 until iter 3000 | |

StandUp has no `fallen_too_long`. Failure is a 6 s timeout or `nan_state`.

## Can a fallen robot outscore recovery?

On the original from-scratch schedule, yes, **before** iteration 1200, if
the robot lies still: progress terms pay 0 while holding, fallen tax is 0,
and a recovery attempt pays action-rate / torque-rate / impact costs. After
iteration 1200 the −0.5 fallen tax is intended to reverse that inequality.
This is an analysis of the implemented weights, not a measured long-run
return comparison.

## Research terms (not on baseline A)

| Experiment | Term | Weight | Formula |
|---|---|---|---|
| C, E | `rb_potential_recovery` | +1.0 | \(0.99\Phi(s')-\Phi(s)\), \(\Phi\in[0,1]\) |
| D, E | `rb_unsuccessful_inactivity` | −0.5 | 1 on unsuccessful inactive frames |

Evaluation always strips these terms and restores the 8 s timeout.

## Physical success is not reward

Standing success used by the research metrics is independent of
`Episode_Reward`:

- \(\lvert z - 0.115\rvert \le 0.025\) m
- tilt \(\le 15^\circ\)
- both feet in `feet_ground_contact`
- body linear speed \(\le 0.15\) m/s and angular speed \(\le 0.80\) rad/s
- mean \(\lvert\dot q\rvert \le 1.50\) rad/s
- optional 3 s continuous hold (`STAND_HOLD_S`)

Validated on `pretrained/alpha_stand.onnx` (see `RESEARCH_RESULTS.md`).
The walking VelStand policy is not expected to satisfy the both-feet /
low-speed standing test on every frame.
