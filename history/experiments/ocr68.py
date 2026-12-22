import cv2,json
from pathlib import Path
from audit48 import read
from cv_bot.carbon_shop import CarbonShopBrain
a=CarbonShopBrain()
r=Path("takeover_backup/night68")
for n,ts in [(68,[708.5,599.4,501.3,673.2,80.5,323.3,217.,87.7,210.,685.2,665.2]),(60,[]),(65,[]),(58,[]),(64,[])]:
 j,v=read(n);c=cv2.VideoCapture(str(v))
 for t in ts or [next(x['t'] for x in j if x.get('action')=='go' and x['wave']==10)]:
  c.set(0,(t+.05)*1000);ok,f=c.read()
  cv2.imwrite(str(r/f'f{n}_{t}.png'),f)
  items=a.scan(f)
  (r/f'f{n}_{t}.json').write_text(json.dumps(items,default=float),'utf8')
  print(n,t,flush=True)
 c.release()
