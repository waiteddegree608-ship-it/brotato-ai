from pathlib import Path
from pack56 import edit
import shutil
r=Path('takeover_backup/night64')
for name in ['carbon_breakout.py','carbon_planner.py']:
 src=Path('cv_bot')/name
 bak=r/name
 if not bak.exists():shutil.copyfile(src,bak)
 assert bak.read_bytes()==src.read_bytes()
s=edit((r/'carbon_breakout.py').read_text('utf8'),'    if lock:\n        future -=','''    if lock:
        # A receding horizon cannot assume the second turn will ever
        # execute. Reward actual progress on the prefix we control.
        gain = math.hypot(px-gx, py-gy) - np.hypot(px+xx[:,3]-gx, py+yy[:,3]-gy)
        future += 0.24 * np.clip(gain, -10., 15.)
        future -=''')
(r/'corner.py').write_text(s,'utf8')
(r/'trial.py').write_text(edit(bak.read_text('utf8'),'from cv_bot import carbon_collect, carbon_breakout, carbon_sweep','from cv_bot import carbon_collect, carbon_sweep\nfrom takeover_backup.night64 import corner as carbon_breakout'),'utf8')
a=Path('testsweep57.py').read_text('utf-8-sig').split('if __name__')[0].replace('night57','night64').replace('q.collect_decision','q.breakout_decision')
exec(compile(a,'test64','exec'))
run('corner',[(n,11,t,frames) for n,t,frames in [(64,33,240),(63,37,168),(58,42,90),(58,31,75),(61,29,117),(57,28,98),(56,54,126),(54,56,94)]])
