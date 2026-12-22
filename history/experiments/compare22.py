import cv2,glob,numpy as np,math
from cv_bot.carbon_vision import CarbonVision
from takeover_backup.night22.trial import CarbonVision as New
cv2.setNumThreads(2)
for vid,t in [('052310',639.5),('050935',710.6),('045324',681.8),('043842',681.1),('002223',753)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 vs=[CarbonVision(),New()];dist=[];pts=[]
 for i in range(96):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  xy=[]
  for v in vs:
   v.set_last_command(0.,0.);xy.append(v.analyze_640(f,t+i/24)['player_640'])
  dist.append(math.dist(*xy));pts.append(xy)
 print(vid,round(max(dist),2),sum(d>12 for d in dist),np.sum(np.linalg.norm(np.diff(pts,axis=0),axis=2)>20,axis=0),flush=True)
