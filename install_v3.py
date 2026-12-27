from pathlib import Path
import shutil
p=Path('src/mjlab_microduck/tasks/__init__.py')
s=p.read_text()
marker='# BEGIN RESEARCH V3'
if marker not in s:
    for name in ('MicroduckStandUpRlCfg','MicroduckVelStandRlCfg','MicroduckOnPolicyRunner','register_mjlab_task'):
        if name not in s: raise SystemExit('Missing upstream symbol: '+name)
    shutil.copy2(p,p.with_suffix('.py.v3-backup'))
    p.write_text(s+'''
# BEGIN RESEARCH V3
from copy import deepcopy as _v3_copy
from mjlab_microduck.research_v3.env_cfg import make_env as _v3_env
for _stage in ('Balance','Rise','Recovery','Motion'):
    for _treatment in (False,True):
        _label = _stage if _treatment else _stage+'Control'
        _rl = _v3_copy(MicroduckVelStandRlCfg if _stage=='Motion' else MicroduckStandUpRlCfg)
        _rl.experiment_name = 'microduck_v3_'+_label.lower()
        register_mjlab_task(task_id='Mjlab-V3-'+_label+'-MicroDuck', env_cfg=_v3_env(_stage,treatment=_treatment), play_env_cfg=_v3_env(_stage,play=True,treatment=_treatment), rl_cfg=_rl, runner_cls=MicroduckOnPolicyRunner)
# END RESEARCH V3
''')
print('V3 registered. Original tasks preserved.')
