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
            if stat_name == "生命窃取" and wave <= 3 and val>0 and stats.get("生命窃取",0)<=0:
                total += 4.
            if val < 0:''')
s=edit(s,'''        if bgr_1280 is not None and (gold is None or gold >= 450):
            g_roi = bgr_1280[22:95, 535:708].copy()''','''        digits = 0
        if bgr_1280 is not None:
            white = (bgr_1280[48:116,500:706].min(2)>175).astype(np.uint8)
            boxes = [(x,x+w) for x,y,w,h,a in cv2.connectedComponentsWithStats(white)[2][1:]
                         if 20<=h<=32 and 6<=w<=26 and 15<=y<=30 and a>60]
            digits = len(boxes)
        mismatch = gold is not None and 1<=digits<=4 and len(str(gold))!=digits
        if bgr_1280 is not None and (gold is None or gold >= 450 or mismatch):
            if 1<=digits<=4:
                left,right = min(x for x,_ in boxes),max(y for _,y in boxes)
                g_roi = bgr_1280[60:110,493+left:507+right].copy()
            else:
                g_roi = bgr_1280[42:119, 500:708].copy()''')
s=edit(s,'''                            gold = int(m_g.group(1))
                            break
        return gold, weapons_owned''','''                            check = int(m_g.group(1))
                            if not digits or len(str(check))==digits:
                                if check != gold:
                                    print(f"[shop-hud] full={gold} digits={digits} crop={check}")
                                gold = check
                                break
        self.last_hud_gold = gold
        return gold, weapons_owned''')
s=edit(s,'        gold = self._after_refresh(wave, gold)','''        gold = self._after_refresh(wave, gold)
        print(f"[shop-hud] W{wave} gold={gold} weapons={weapons_owned} rolls={rerolls_done}")''')
(r/'trial_shop.py').write_text(s,'utf8')
from takeover_backup.night67.carbon_shop import CarbonShopBrain as Old
from takeover_backup.night67.trial_shop import CarbonShopBrain as New
a,b=Old(),New()
import json
for f in r.glob('g*.png'):
 if not f.with_suffix('.json').exists():continue
 im=cv2.imread(str(f));it=json.loads(f.with_suffix('.json').read_text('utf8'))
 v={'g67712.3':472,'g67708.8':472,'g63785.2':78,'g64797.0':5,'g66528.1':8,'g65703.4':38}[f.stem]
 for z in [it,[(x,y,'4' if v>9 else '48',c) if y<112 and 480<x<680 else (x,y,t,c) for x,y,t,c in it]]:
    g=b.parse_hud_gold_and_weapons(z,im)[0];print(v,g,flush=True);assert g==v
for n,ts in [(63,[87.8]),(64,[143.3]),(62,[279.8,285.8]),(67,[88.3,135.3]),(65,[77.1]),(60,[342.0])]:
 j,v=read(n);c=cv2.VideoCapture(str(v))
 for t in ts:
    x=next(e for e in j if e.get('t')==t and e['event']=='upgrade')
    c.set(0,(t+.05)*1000);ok,f=c.read();items=a.scan(f)
    for p in (a,b):
        p.reset_run();p.last_stats=x['stats'].copy()
        print(n,t,p.pick_best_upgrade(items,x['wave'],f)[2],flush=True)
 c.release()
