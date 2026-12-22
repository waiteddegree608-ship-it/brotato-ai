from pathlib import Path
from pack56 import edit
import shutil
r=Path('takeover_backup/night65');r.mkdir(exist_ok=True)
src=Path('cv_bot/carbon_shop.py')
bak=r/src.name
if not bak.exists(): shutil.copyfile(src,bak)
assert bak.read_bytes()==src.read_bytes()
s=bak.read_text('utf8')
s=edit(s,'            elif stat_name == "速度" and val > 0.0:', '''            elif stat_name == "攻击速度" and 7 <= wave <= 10 and val > 0:
                deficit = max(0, 35 - stats.get("攻击速度", 99))
                urgent = min(val, deficit) if stats.get("远程伤害", 0) >= wave-3 else 0.
                total += urgent * max(w, 20.) + (val-urgent)*w
            elif stat_name == "速度" and val > 0.0:''')
s=edit(s,'                total += (19. if wave >= 4 else 16.) * need', '''                if 7 <= wave <= 10 and stats.get("生命窃取", 0) >= 4:
                    total += 8. * min(need, max(0., 12 - speed_now))
                total += (19. if wave >= 4 else 16.) * need''')
s=edit(s,'        # Priority Tier 0: Discount & Compounding engines MUST be bought BEFORE spending gold on anything else!', '''        # Defer a new discount or a second healing engine when the next
        # waves need immediate damage or mobility. Never spend piggy principal.
        if 8 <= wave <= 10 and weapons_owned == 6:
            slow = stats.get("速度",99) < 10
            low_rate = stats.get("攻击速度",99) < 30
            if slow or low_rate:
                if "优惠券" in text and (wave >= 9 or (slow and low_rate)):
                    return 2, 0.
                if "花园" in text and stats.get("生命窃取",0) >= 8:
                    return 2, 0.
        # Otherwise retain the existing discount and savings priorities.''')
(r/'trial_shop.py').write_text(s,'utf8')
from takeover_backup.night65.carbon_shop import CarbonShopBrain as Old
from takeover_backup.night65.trial_shop import CarbonShopBrain as New
import cv2,json
from audit48 import read
a,b=Old(),New()
for n in [64,65,58,63,56]:
 j,v=read(n);c=cv2.VideoCapture(str(v))
 for x in j:
    w=x.get('wave',0)
    if not 7<=w<=10:continue
    up=x.get('event')=='upgrade'
    if up and '升级卡#' not in x['desc']:continue
    if not up and not (x.get('action') in ('buy','lock') and any(k in x['desc'] for k in ('优惠券','花园','咖啡','小型弹匣','磨刀石','帽','合T','弹弓I川I'))):continue
    c.set(0,(x['t']+.05)*1000);ok,f=c.read()
    if not ok:continue
    items=a.scan(f);choices=[]
    for p in a,b:
        p.reset_run();p.last_stats=x['stats'].copy()
        ans=p.pick_best_upgrade(items,w,f) if up else p.decide_shop_click(items,0,{},f,w,1)
        choices.append(ans[2])
    print(n,w,x['t'],choices[0],('=> '+choices[1] if choices[0].split('(')[0]!=choices[1].split('(')[0] else ''),flush=True)
 c.release()

