import cv2,glob,numpy as np
from cv_bot.carbon_vision import CarbonVision
v=CarbonVision()
c=cv2.VideoCapture(glob.glob('recordings/*052310.mp4')[0]); c.set(0,639500)
out=[]
for i in range(96):
 f=cv2.resize(c.read()[1],(640,400),interpolation=0)
 v.set_last_command(0.,0.);d=v.analyze_640(f,639.5+i/24)
 x,y=map(round,d['player_640'])
 if i>=80:
  print(i,round(639.5+i/24,3),x,y,v._lost_frames)
  cv2.circle(f,(x,y),15,(255,255,0),1);out.append(f[176:356,324:574])
cv2.imwrite("tracker22.png",np.vstack([np.hstack(out[j:j+4]) for j in range(0,16,4)]))
