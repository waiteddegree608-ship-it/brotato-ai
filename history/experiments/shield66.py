from pathlib import Path
from pack56 import edit
import shutil
r=Path('takeover_backup/night66')
src=Path('cv_bot/carbon_shop.py')
bak=r/src.name
if not bak.exists():shutil.copyfile(src,bak)
assert src.read_bytes()==bak.read_bytes()
s=edit(bak.read_text('utf8'),'        # Defer a new discount', '''        # A fragile build with recurring healing still needs to survive
        # the second charge. Prioritize simultaneous HP and armor gains.
        if (7 <= wave <= 10 and weapons_owned == 6 and
                0 < stats.get("最大生命值",99) < 15+2*wave and
                stats.get("护甲",99) <= 4 and stats.get("生命窃取",0) >= 4):
            gains = {k:int(n) for sign,n,k in _STAT_MOD_RE.findall(t_nosp)
                     if sign in ("+", "十")}
            if gains.get("最大生命值",0)>=3 and gains.get("护甲",0)>=1 and sc>=90:
                sc += 52.
        # Defer a new discount''')
(r/'trial_shop.py').write_text(s,'utf8')
from takeover_backup.night66.carbon_shop import CarbonShopBrain as Old
from takeover_backup.night66.trial_shop import CarbonShopBrain as New
import cv2
from audit48 import read
a,b=Old(),New()
for n,t in [(66,506.4),(65,516.8),(64,682.1),(63,625.3),(58,545.4)]:
 j,v=read(n);x=next(e for e in j if e.get('t')==t and e['event']=='shop')
 c=cv2.VideoCapture(str(v));c.set(0,(t+.05)*1000);ok,f=c.read();c.release()
 items=a.scan(f)
 for p in a,b:
    p.reset_run();p.last_stats=x['stats'].copy()
    print(n,t,p.decide_shop_click(items,1,{},f,x['wave'],1)[2],flush=True)
