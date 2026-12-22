from pathlib import Path
import shutil,json
from pack56 import edit
r=Path('takeover_backup/night64')
for file in ('NIGHTLY_20261221.md','logs/reviews/carbon_run_20261221_202029.done.json','cv_bot/runner.py'):
 p=Path(file)
 b=r/p.name
 if not b.exists():shutil.copyfile(p,b)
 assert b.read_bytes()==p.read_bytes()
 s=b.read_text('utf8')
 if file.endswith('.py'):
    s=edit(s,'    trail = deque(maxlen=260)','    last_pressure = float("-inf")\n    trail = deque(maxlen=260)')
    s=edit(s,'                # Measure each breakout at entry and after 0.4 and 1.0 seconds.', '''                # Log the actual camera-adjusted lock separately from the
                # candidate endpoint. Sample calm periods too for survivor comparisons.
                if wave_est in (10, 11, 12, 15, 17, 19) and (breakout or now-last_pressure >= .2):
                    goal = getattr(planner, "_exit_goal", None)
                    anchor = [round(float(x),1) for x in goal[2:]] if goal else None
                    log(dict(event="pressure", wave=wave_est, t=trail[-1][0],
                             anchor=anchor, frame=trail[-1][:14]))
                    last_pressure = now
                # Measure each breakout at entry and after 0.4 and 1.0 seconds.''')
    compile(s,file,'exec')
 else:
    s=edit(s,'画面尚有62鞋可买，后续查移速收益','放大原帧更正为62金蘑菇（+3再生、-2幸运），并非移速鞋')
    if file.endswith('json'):json.loads(s)
 (r/('new_'+p.name)).write_bytes(s.encode('utf8'))
for file in ('NIGHTLY_20261221.md','logs/reviews/carbon_run_20261221_202029.done.json','cv_bot/runner.py'):
 shutil.copyfile(r/('new_'+Path(file).name),file)
print('OK')
