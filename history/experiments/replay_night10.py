import cv2,numpy as np,glob,time
from cv_bot.window_run import game_bgr_640
from cv_bot.carbon_vision import CarbonVision
for vid,t in [('021815',1017),('020756',475),('000017',1171)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 times=[[],[]];v=CarbonVision()
 for i in range(48):
  a=cv2.cvtColor(c.read()[1],cv2.COLOR_BGR2BGRA)
  fs=[lambda x:x[::2,::2,:3].copy(),game_bgr_640]
  for k in (i%2,1-i%2):
   start=time.perf_counter()
   for _ in range(4):b=fs[k](a)
   times[k].append((time.perf_counter()-start)*250)
  z=game_bgr_640(a)
  assert np.array_equal(z,fs[0](a))
  v.set_last_command(0.,0.);v.analyze_640(z,t+i/24)
 print(vid,np.median(times,axis=1),flush=True)
