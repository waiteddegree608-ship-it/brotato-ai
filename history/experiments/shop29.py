import cv2,glob
from takeover_backup.night29.carbon_shop import CarbonShopBrain as Old
from takeover_backup.night29.trial import CarbonShopBrain as New
a,b=Old(),New()
for vid,w,t in [('071805',10,652.1),('041340',8,476.0),('071805',10,657.1),('070307',9,552.6),('071805',10,649.5)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 f=c.read()[1];items=a.scan(f)
 print(t,flush=True)
 for p in [a,b]:
  p.reset_run();print(p.decide_shop_click(items,2,{},f,w)[2],p.last_stats.get('护甲'),p.last_stats.get('最大生命值'),flush=True)
