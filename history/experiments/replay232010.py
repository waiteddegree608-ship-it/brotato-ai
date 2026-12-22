import cv2,json,glob
from pathlib import Path
from cv_bot.carbon_shop import CarbonShopBrain
from takeover_backup.review232010.carbon_shop import CarbonShopBrain as Old
cv2.setNumThreads(2)
c=cv2.VideoCapture(glob.glob('recordings/*232024*mp4')[0])
b=CarbonShopBrain();old=Old.__new__(Old);old.ocr=b.ocr;old.reset_run()
for i,t in enumerate((294,297.7,301.1,304.6)):
 c.set(0,t*1000);f=c.read()[1]
 file=Path('takeover_backup/review232010/%s.json'%t)
 if not file.exists():file.write_text(json.dumps(b.scan(f),default=float))
 items=json.loads(file.read_text())
 if i==3:
  items=[r for r in items if not ('/' in r[2] and r[1]>540)]
  items.append([789,580,'武器(5/6)',1.])
 for bot in [old,b]:
  a=bot.decide_shop_click(items,i,{},f,5,2)
  print(t,bot is old,a)
  if bot is b:
   assert a[3]==['lock','buy','lock','buy'][i],a
   if i==2:assert a[4]=='inv_cancel_done'
   if i==3:assert a[:2]==(115,434) and "弹弓" in a[2]

