from takeover_backup.night31.carbon_shop import CarbonShopBrain as Old
from takeover_backup.night31.trial import CarbonShopBrain as New
import glob,cv2
a,b=Old(),New()
for vid,t,opening,target,n in [('074830',631.4,536,294,2),('003907',644.6,370,203,0),('012603',758.3,439,241,2),('021815',867.1,230,126,1),('074830',623.4,536,294,1)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 f=c.read()[1];items=a.scan(f)
 for p in (a,b):
  p.reset_run();p.has_piggy_bank=True;p.ocr._savings=dict(wave=10,opening=opening,target=target)
  print(vid,p.decide_shop_click(items,2,{},f,10,n)[2],flush=True)
