from pathlib import Path
from pack56 import edit
import shutil
r=Path('takeover_backup/night65')
src=Path('cv_bot/carbon_planner.py')
bak=r/src.name
if not bak.exists():shutil.copyfile(src,bak)
assert src.read_bytes()==bak.read_bytes()
s=edit(bak.read_text('utf8'),"if self._wave == 8 and '_pur_view'", "if self._wave in (8,16) and '_pur_view'")
s=edit(s,'if 140. <= math.hypot(vx, vy) <= 315.', 'if (120. if self._wave == 16 else 140.) <= math.hypot(vx, vy) <= 315.')
(r/'trial.py').write_text(s,'utf8')
a=Path('testsweep57.py').read_text('utf-8-sig').split('if __name__')[0].replace('night57','night65').replace('q.collect_decision','q.coasted_dashes')
exec(compile(a,'dash65','exec'))
run('dash',[(65,16,43,154),(65,16,33,136),(1,16,42,144),(1,16,51,130),(65,16,20,110),(1,16,22,110)])
