import cv2,json,glob,math
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
from takeover_backup.review234650.carbon_planner import CarbonPlanner as Old
cv2.setNumThreads(2)
totals={lag:[0,0,0,0] for lag in (.020,.038,.055)}
for vid,log,wave,t,n in [('234659','234650',8,460,144),('232024','232010',8,489,48),('233156','233147',11,773,36),('233156','233147',11,786,24),('233156','233147',11,767,96),('222025','222016',11,716,96),('232024','232010',8,500,72)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'*mp4')[0]);c.set(0,t*1000)
 stats=json.loads(open(glob.glob('logs/*'+log+'.jsonl')[0],encoding='utf8').readlines()[-1])['stats']
 v=CarbonVision();ps=[Old()]+[CarbonPlanner() for lag in totals]
 for p in ps:p.set_combat_context(wave,stats,6)
 danger=[0,0];toward=[0,0];changes=0
 for i in range(n):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  v.set_last_command(0.,0.);d=v.analyze_640(f,t+i/24);x,y=d['player_grid']
  dx,dy=ps[0]._last_dir
  original=ps[0].compute(d)
  if not d['chargers_g']:
   continue
  for lag,pl in zip(totals,ps[1:]):
   pl.__dict__.update(ps[0].__dict__)
   pl._last_dir=(dx,dy)
   d['input_lag']=lag
   acts=[original,pl.compute(d)]
   toward=[0,0];danger=[0,0]
   speed=72.5*(1+stats['速度']/100)
   for k,(a,b,r) in enumerate(acts):
    for cx,cy,vx,vy in d['chargers_g']:
     rx=x-cx+(speed*dx-vx)*lag;ry=y-cy+(speed*dy-vy)*lag
     ux,uy=speed*a-vx,speed*b-vy
     tau=max(0,min(.24,-(rx*ux+ry*uy)/max(1,ux*ux+uy*uy)))
     toward[k]+=int(math.hypot(rx+ux*tau,ry+uy*tau)<13.8)
    danger[k]+=int(any(d['enemy_edt'][int(y+b*l),int(x+a*l)]<=5 or d['bullet_edt'][int(y+b*l),int(x+a*l)]<=5 for l in (4,8,12)))
   for k,vv in enumerate(toward+danger):totals[lag][k]+=vv
 print(t,totals,flush=True)
