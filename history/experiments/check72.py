from audit48 import read
import cv2,json,shutil
from pathlib import Path
from cv_bot.carbon_shop import CarbonShopBrain
r=Path('takeover_backup/night72')
for name in ('carbon_shop.py','carbon_planner.py','carbon_breakout.py'):
 if not (r/name).exists():shutil.copyfile('cv_bot/'+name,r/name)
j,v=read(72);c=cv2.VideoCapture(str(v));a=CarbonShopBrain()
for t in (686.9,683.7,680.4,667.6,663.2):
 e=next(x for x in j if x.get('t')==t and x['event']=='shop');print(e['stats'])
 c.set(0,(t+.05)*1000);f=c.read()[1];items=a.scan(f)
 cv2.imwrite(str(r/f'{t}.png'),f);(r/f'{t}.json').write_text(json.dumps(items,default=float),'utf8')
 print([x[2] for x in items if 120<x[1]<490 and x[0]<975])
 a.last_stats=e['stats'].copy()
 print(a._scan_equipped_weapon_tiers(f,6),a.decide_shop_click(items,0,{},f,10,2))


