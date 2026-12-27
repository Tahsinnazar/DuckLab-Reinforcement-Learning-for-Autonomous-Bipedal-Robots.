from pathlib import Path
import shutil
p = Path('src/mjlab_microduck/tasks/__init__.py')
if not p.is_file(): raise SystemExit('Run from microduck_rl root')
s = p.read_text()
marker = '# BEGIN RESEARCH MILESTONES'
if marker not in s:
    shutil.copy2(p, p.with_suffix('.py.research-backup'))
    p.write_text(s + """
# BEGIN RESEARCH MILESTONES
from copy import deepcopy as _research_copy
from mjlab_microduck.research.five_star_env_cfg import make_five_star_env_cfg
_research_rl = _research_copy(MicroduckStandUpRlCfg)
_research_rl.experiment_name = 'microduck_five_star'
register_mjlab_task(
    task_id='Mjlab-FiveStar-Flat-MicroDuck',
    env_cfg=make_five_star_env_cfg(),
    play_env_cfg=make_five_star_env_cfg(play=True),
    rl_cfg=_research_rl,
    runner_cls=MicroduckOnPolicyRunner,
)
# END RESEARCH MILESTONES
""")
print('Registration installed; run uv run list-envs to verify.')
