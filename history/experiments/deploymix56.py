from pathlib import Path
import shutil
root=Path('takeover_backup/night56')
dest=Path('cv_bot')
files=[('mix_'+k+'.py','carbon_'+k+'.py') for k in ('collect','shop','planner')]+[('mix_runner.py','runner.py')]
for a,b in files:
 assert (dest/b).read_bytes()==(root/b).read_bytes(),b
 compile((root/a).read_text('utf-8-sig'),b,'exec')
for a,b in files:shutil.copyfile(root/a,dest/b)
print('installed',files)
