from pathlib import Path
import shutil,sys
root=Path('takeover_backup/night57')
dest=Path('cv_bot')
files=[('carbon_sweep.py','carbon_sweep.py'),('candidate.py','carbon_planner.py')]
if 'wall' in sys.argv:files.append(('../night56/wall57.py','carbon_breakout.py'))
for a,b in files:
 if a==b:assert not (dest/b).exists()
 else:assert (dest/b).read_bytes()==(root/b).read_bytes(),b
 compile((root/a).read_text('utf-8-sig'),b,'exec')
for a,b in files:shutil.copyfile(root/a,dest/b)
print('installed',files)
