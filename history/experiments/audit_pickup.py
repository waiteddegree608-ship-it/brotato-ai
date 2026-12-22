import cv2,glob,math
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
from takeover_backup.carbon_planner import CarbonPlanner as Old
cv2.setNumThreads(2)
c=cv2.VideoCapture(glob.glob('recordings/*222025*')[0])
for t in (106,440,625):
 c.set(0,t*1000);v=CarbonVision();a=Old();b=CarbonPlanner();stats=[0]*6
 for i in range(120):
  f=c.read()[1];f=cv2.resize(f,(640,400),interpolation=cv2.INTER_NEAREST)
  if not v.is_combat_frame(f):continue
  v.set_last_command(0.,0.);d=v.analyze_640(f,100+i/24)
  b._last_dir=a._last_dir
  p=a.compute(d);q=b.compute(d)
  x,y=d['player_grid']
  def hits(m):
   u,w=m[:2]
   return sum(1 for j,k in d['coins'] if math.hypot(j/2-x,k/2-y)>5 and min(math.hypot(j/2-x-u*l,k/2-y-w*l) for l in (6,12,17))<9)
  stats[0]+=1;stats[1]+=bool(d['coins']);stats[2]+=p[:2]!=q[:2];stats[3]+=hits(p);stats[4]+=hits(q);stats[5]+=bool(d['chargers_g']) and p[:2]!=q[:2]
 print(t,stats)
