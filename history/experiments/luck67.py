from pathlib import Path
from pack56 import edit
import shutil,cv2
from audit48 import read
r=Path('takeover_backup/night67')
src=Path('cv_bot/carbon_shop.py')
bak=r/src.name
if not bak.exists():shutil.copyfile(src,bak)
assert src.read_bytes()==bak.read_bytes()
s=edit(bak.read_text('utf8'),'            if val < 0:', '''            if stat_name == "幸运" and 1 <= wave <= 6:
                # First cheap points compete with filler. Avoid paying for
                # luck by giving up an immediately useful combat upgrade.
                luck = stats.get("幸运",0)
                early = 6.2 if wave <= 4 else 4.6
                if val > 0:
                    first = min(val,max(0,10-luck))
                    second = min(val-first,max(0,20-luck-first))
                    total += min(62., first*early + second*3. + (val-first-second)*w)
                else:
                    total += val*(3.0 if luck < 10 else w)
                continue
            if val < 0:''')
(r/'trial_shop.py').write_text(s,'utf8')
from takeover_backup.night67.carbon_shop import CarbonShopBrain as Old
from takeover_backup.night67.trial_shop import CarbonShopBrain as New
a,b=Old(),New()
for n,ts in [(63,[87.8]),(64,[143.3]),(62,[279.8,285.8]),(67,[88.3,135.3]),(65,[77.1]),(60,[342.0])]:
 j,v=read(n);c=cv2.VideoCapture(str(v))
 for t in ts:
    x=next(e for e in j if e.get('t')==t and e['event']=='upgrade')
    c.set(0,(t+.05)*1000);ok,f=c.read();items=a.scan(f)
    for p in (a,b):
        p.reset_run();p.last_stats=x['stats'].copy()
        print(n,t,p.pick_best_upgrade(items,x['wave'],f)[2],flush=True)
 c.release()
