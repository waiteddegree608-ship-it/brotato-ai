import cv2,glob,math
from cv_bot.carbon_vision import CarbonVision
from takeover_backup.night03.carbon_vision import CarbonVision as Old
cv2.setNumThreads(2)
for vid,t,n in [('003907',678,48),('003907',668,80),('000017',1170,92),('002223',838,96)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 vs=[Old(),CarbonVision()]; dif=0; errors=[[],[]];prev=None
 for i in range(n):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  for v in vs:v.set_last_command(0.,0.)
  a,b=[v.analyze_640(f,t+i/24)['projs'] for v in vs]
  if prev:
   for x,y,u,w,r,s in prev:
    for k,(vx,vy) in enumerate([(u,w),(r,s)]):
     errors[k].append(min([math.hypot(x+vx/24-j,y+vy/24-l) for j,l,*_ in a]+[15]))
  prev=[(*m,*h[2:]) for m,h in zip(a,b) if m!=h]
  if prev and t==678:print(i,len(prev),[tuple(map(round,z)) for z in prev[:1]])
  dif+=len(prev)
 print(vid,t,dif,[sum(e) for e in errors],flush=True)
