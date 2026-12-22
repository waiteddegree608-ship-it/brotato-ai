from pathlib import Path
from pack56 import edit
import shutil
r=Path('takeover_backup/night66')
src=Path('cv_bot/carbon_planner.py')
bak=r/src.name
if not bak.exists():shutil.copyfile(src,bak)
assert src.read_bytes()==bak.read_bytes()
s=edit(bak.read_text('utf8'),"self._wave in (8,16) and '_pur_view'", "self._wave in (8,9,16) and '_pur_view'")
s=edit(s,'120. if self._wave == 16 else 140.', '120. if self._wave in (9,16) else 140.')
(r/'trial.py').write_text(s,'utf8')
a=Path('testsweep57.py').read_text('utf-8-sig').split('if __name__')[0].replace('night57','night66').replace('q.collect_decision','q.coasted_dashes')
exec(compile(a,'dash65','exec'))
run('dash',[(66,9,58,128),(66,9,25,108),(65,9,57,120),(64,9,55,110),(63,9,57,120),(58,9,56,118)])
