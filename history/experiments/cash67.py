import cv2,json
from pathlib import Path
from audit48 import read
from cv_bot.carbon_shop import CarbonShopBrain
a=CarbonShopBrain()
r=Path("takeover_backup/night67")
for n,t in [(67,712.3),(67,708.8),(65,703.4),(63,785.2),(64,797.0),(66,528.1)]:
 j,v=read(n);c=cv2.VideoCapture(str(v));c.set(0,(t+.05)*1000);ok,f=c.read();c.release()
 cv2.imwrite(str(r/f'g{n}{t}.png'),f)
 items=a.scan(f)
 (r/f'g{n}{t}.json').write_text(json.dumps(items,default=float),'utf8')
 print(n,t,[e for e in items if 480<=e[0]<=680 and e[1]<112],a.parse_hud_gold_and_weapons(items,f),a.decide_shop_click(items,0,{},f,10 if n!=66 else 8,1)[2],flush=True)
