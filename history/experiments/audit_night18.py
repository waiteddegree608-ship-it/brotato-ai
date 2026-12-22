from cv_bot.carbon_shop import CarbonShopBrain
from takeover_backup.night18.carbon_shop import CarbonShopBrain as Old
import cv2,json,glob,pathlib
for vid,t in [('042920',142),('042920',145),('042920',130),('041340',116),('041340',122)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000);f=c.read()[1];c.release()
 p=pathlib.Path('takeover_backup/night18/%s.json'%t)
 if not p.exists():p.write_text(json.dumps(CarbonShopBrain().scan(f),default=float))
 items=json.loads(p.read_text());acts=[cls().decide_shop_click(items,0,{},f,3)[2:4] for cls in (Old,CarbonShopBrain)]
 print(t,acts,flush=True)
 if t in (142,145):assert [a[1] for a in acts]==['reroll','go']
 else:assert acts[0]==acts[1]
