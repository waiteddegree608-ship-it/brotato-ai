from pathlib import Path
from pack56 import edit
import shutil
r=Path('takeover_backup/night65')
src=Path('cv_bot')
files=['carbon_routes.py','carbon_planner.py','carbon_shop.py','runner.py']
if not (r/'runner.py').exists():shutil.copyfile(src/'runner.py',r/'runner.py')
for name in files:assert (r/name).read_bytes()==(src/name).read_bytes()
s=edit((r/'room.py').read_text('utf8'),'pursuers, base, totals):','pursuers, base, totals, check_room=False):')
s=edit(s,"    if d['enemy_count']>=14 and not d['slash_tele_count']:", """    exits=None
    if check_room and d['enemy_count']>=14 and not d['slash_tele_count']:""")
s=edit(s,'lag_ms=round(lag*1000),pursuit=bool(pursuers))','''lag_ms=round(lag*1000),pursuit=bool(pursuers),
                      open_turns=None if exits is None else [int(exits[j]) for j in (base,k)])''')
p=edit((r/'trial.py').read_text('utf8'),'self.pursuers, base, totals)','self.pursuers, base, totals, check_room=self._wave in (11,12))').replace('observation in W8.', 'observation in W8 and W16.')
u=edit((r/'runner.py').read_text('utf8'),'wave_est in (10, 11, 12, 15, 17, 19)','wave_est in (10, 11, 12, 15, 16, 17, 19)')
for name,code in zip(files,[s,p,(r/'trial_shop.py').read_text('utf8'),u]):
 compile(code,name,'exec')
 (r/('installed_'+name)).write_text(code,'utf8')
for name in files:shutil.copyfile(r/('installed_'+name),src/name)
print('Installed challenge 66-75')
