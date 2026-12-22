import cv2,glob,numpy as np,math
from cv_bot.carbon_vision import CarbonVision
from takeover_backup.night17.carbon_vision import CarbonVision as Old
cv2.setNumThreads(2)
for vid,t in [('041340',710),('041340',705.8),('041340',693),('003907',678),('005246',778),('002223',840),('021815',1017),('014332',690)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 vs=[Old(),CarbonVision()];adds=[];errs=[[],[]];last=[]
 for i in range(48):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  for v in vs:v.set_last_command(0.,0.)
  a,b=[v.analyze_640(f,t+i/24) for v in vs]
  if len(a['projs'])!=len(b['projs']):adds.append((i,len(a['projs']),len(b['projs'])))
  for k,d in enumerate((a,b)):
   if t==710 and 37<=i<=42:print(i,k,[tuple(round(z/2) for z in r) for r in d['projs'] if abs(r[0]-320)<110])
   if last:
    for x,y,vx,vy in last[k]:
     errs[k].append(min([math.hypot(x+vx/24-j,y+vy/24-l) for j,l,*_ in b['projs']]+[15]))
  last=[a['projs'],b['projs']]
 print(vid,t,adds,[round(np.mean(q),2) if q else None for q in errs],flush=True)
