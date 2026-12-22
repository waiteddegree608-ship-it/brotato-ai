import cv2,numpy as np,glob,json,sys
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
cv2.setNumThreads(2)
c=cv2.VideoCapture(glob.glob('recordings/*223712*mp4')[0]);c.set(0,392000)
v=CarbonVision();p=CarbonPlanner()
p.set_combat_context(7,json.loads(open('logs/carbon_run_20261220_223712.jsonl',encoding='utf8').readlines()[-1])['stats'],6)
from takeover_backup.v2.carbon_planner import CarbonPlanner as Old
old=Old();old.set_combat_context(7,p._stats,6)
for i in range(180):
 f=cv2.resize(c.read()[1],(640,400),interpolation=cv2.INTER_NEAREST)
 v.set_last_command(0.,0.);d=v.analyze_640(f,392+i/24);p._last_dir=old._last_dir;u,w,k=old.compute(d);a,b,r=p.compute(d)
 x,y=d['player_grid'];ix,iy=round(x),round(y)

 if (a,b)!=(u,w):
  def info(u,w):
   pts=[(int(min(319,max(0,x+u*t))),int(min(199,max(0,y+w*t)))) for t in (5,10,15,20)]
   return (round(u),round(w),round(min(d['enemy_edt'][j,i] for i,j in pts)),round(min(d['bullet_edt'][j,i] for i,j in pts)))
  print(round(d['t'],2),ix,iy,info(u,w),info(a,b),k,r)
