import cv2,json,glob,math
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
cv2.setNumThreads(2)
c=cv2.VideoCapture(glob.glob('recordings/*233156*mp4')[0])
stats=json.loads(open(glob.glob('logs/*233147.jsonl')[0],encoding='utf8').readlines()[-1])['stats']
for t in (773,786):
 c.set(0,t*1000);v=CarbonVision();p=CarbonPlanner();p.set_combat_context(11,stats,6)
 for i in range(36 if t==773 else 24):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  v.set_last_command(0.,0.);d=v.analyze_640(f,t+i/24);x,y=d['player_grid'];a,b,r=p.compute(d)
  if i>=7:print(round(t+i/24,2),round(x),round(y),round(d['enemy_edt'][int(y),int(x)]),[round(z) for z in d['nearest_mob_g']] if d['nearest_mob_g'] else [],round(a),round(b),r)
