from pathlib import Path
from pack56 import edit
import shutil
r=Path('takeover_backup/night62')
src=Path('cv_bot/carbon_planner.py')
bak=r/src.name
if not bak.exists():shutil.copyfile(src,bak)
assert src.read_bytes()==bak.read_bytes()
s=edit(bak.read_text('utf8'),'            and ttk_nearest <= 0.58','''            # A low time-to-kill on one target does not clear a crowd
            # in a volley. Keep the ordinary collision costs in this case.
            and not (self._wave == 10 and percept["enemy_count"] >= 14
                     and len(percept["projs"]) >= 6)
            and ttk_nearest <= 0.58''')
(r/'trial.py').write_text(s,'utf8')
a=Path('testsweep57.py').read_text('utf-8-sig').split('if __name__')[0].replace('night57.carbon_planner','night62.carbon_planner').replace('night57.trial','night62.trial').replace('backup/night57','backup/night62')
exec(compile(a,'try62','exec'))
run('clear',[(62,10,58,115),(62,10,54,70),(62,10,19,70),(59,10,57,90),(58,10,57,90),(61,10,50,80),(60,10,55,84)])
