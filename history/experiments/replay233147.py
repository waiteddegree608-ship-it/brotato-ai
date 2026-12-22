import cv2,json,glob,math
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
from takeover_backup.review233147.carbon_planner import CarbonPlanner as Old
cv2.setNumThreads(2)
for vid,log,wave,t,n in [('233156','233147',11,773,36),('233156','233147',11,786,24),('233156','233147',11,767,96),('222025','222016',11,716,96),('232024','232010',8,500,72)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'*mp4')[0]);c.set(0,t*1000)
 stats=json.loads(open(glob.glob('logs/*'+log+'.jsonl')[0],encoding='utf8').readlines()[-1])['stats']
 v=CarbonVision();ps=[Old(),CarbonPlanner()]
 for p in ps:p.set_combat_context(wave,stats,6)
 danger=[0,0];toward=[0,0];changes=0
 for i in range(n):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  v.set_last_command(0.,0.);d=v.analyze_640(f,t+i/24);x,y=d['player_grid'];acts=[p.compute(d) for p in ps]
  if acts[0][:2]!=acts[1][:2]:
   changes+=1
   if n<=36: print(round(t+i/24,3),[(round(a),round(b),r) for a,b,r in acts])
  for k,(a,b,r) in enumerate(acts):
   ct=ps[1]._close_contact
   if ct and 0<d['t']-ct[0]<.23:toward[k]+=int(a*ct[1]+b*ct[2]<-.25)
   danger[k]+=int(any(d['enemy_edt'][int(y+b*l),int(x+a*l)]<=5 or d['bullet_edt'][int(y+b*l),int(x+a*l)]<=5 for l in (4,8,12)))
 print(t,changes,'toward',toward,'danger',danger,flush=True)
