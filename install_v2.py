from pathlib import Path
import shutil
p=Path('src/mjlab_microduck/tasks/__init__.py')
s=p.read_text()
marker='# BEGIN RESEARCH V2'
if marker not in s:
    shutil.copy2(p,p.with_suffix('.py.v2-backup'))
    p.write_text(s+'''
# BEGIN RESEARCH V2
from copy import deepcopy as _v2_copy
from mjlab_microduck.research_v2.env_cfg import make_env as _v2_env
for _v2_stage in ('Balance', 'Rise', 'Recovery'):
    _v2_rl = _v2_copy(MicroduckStandUpRlCfg)
    _v2_rl.experiment_name = 'microduck_v2_' + _v2_stage.lower()
    register_mjlab_task(task_id='Mjlab-V2-' + _v2_stage + '-MicroDuck',
        env_cfg=_v2_env(_v2_stage), play_env_cfg=_v2_env(_v2_stage, play=True),
        rl_cfg=_v2_rl, runner_cls=MicroduckOnPolicyRunner)
# END RESEARCH V2
''')
print('V2 registered; V1 preserved.')
