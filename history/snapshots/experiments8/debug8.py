import glob,cv2,json,math,numpy as np,sys
from debug_red import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
cv2.setNumThreads(2)
c=cv2.VideoCapture(glob.glob('recordings/*224917*mp4')[0])
stats=json.loads(open(glob.glob('logs/*224917.jsonl')[0],encoding='utf8').readlines()[-1])['stats']
for start,end in [(567.3,569.1),(575.3,577.8)]:
 v=CarbonVision();p=CarbonPlanner();p.set_combat_context(8,stats,6)
 c.set(0,start*1000)
 for i in range(int((end-start)*24)):
  f=cv2.resize(c.read()[1],(640,400),interpolation=cv2.INTER_NEAREST)
  v.set_last_command(0.,0.);d=v.analyze_640(f,start+i/24);a,b,r=p.compute(d)
  x,y=d['player_grid'];ix,iy=round(x),round(y)
