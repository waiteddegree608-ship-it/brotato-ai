import cv2,glob,json,math
from cv_bot.carbon_vision import CarbonVision
from takeover_backup.night07.lag_trial import CarbonPlanner
from takeover_backup.night07.carbon_planner import CarbonPlanner as Old
cv2.setNumThreads(2)
for vid,log,w,t in [('014332','014323',11,689),('003907','003858',11,677),('005246','005237',11,777),('012603','012554',11,794),('000017','000008',16,1171)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 js=list(map(json.loads,open(glob.glob('logs/*'+log+'.jsonl')[0],encoding='utf8')))
 stats=js[-1]['stats']; tr=[j['trail'] for j in js if 'trail' in j][-1]
 v=CarbonVision();ps=[Old(),CarbonPlanner()];speed=72.5*(1+stats['速度']/100)
 for p in ps:p.set_combat_context(w,stats,6)
 seq=[]; hits=[0,0];enemy=[0,0];diff=0;dist=[0,0]
 for i in range(80):
  now=t+i/24
  if now>tr[-1][0]:break
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  v.set_last_command(0.,0.);d=v.analyze_640(f,now);x,y=d['player_grid']
  d['input_lag']=.038
  prev=min(tr,key=lambda r:abs(r[0]-now+.03))[3:5]
  for p in ps:p._last_dir=tuple(prev)
  acts=[p.compute(d)[:2] for p in ps]
  seq.append((d,x,y,prev,acts))
 for i,(d,x,y,prev,acts) in enumerate(seq[:-3]):
  if acts[0]==acts[1]:continue
  diff+=1
  for k,(a,b) in enumerate(acts):
   nearest=25;ed=30
   for l in range(1,min(6,len(seq)-i)):
    dd=seq[i+l][0];dt=l/24
    px=x+speed*(prev[0]*.038+a*(dt-.038));py=y+speed*(prev[1]*.038+b*(dt-.038))
    ed=min(ed,d['enemy_edt'][max(0,min(199,int(py))),max(0,min(319,int(px)))])
    nearest=min([nearest]+[math.hypot(px-bx/2,py-by/2) for bx,by,*_ in dd['projs']])
   hits[k]+=int(nearest<=9.5);dist[k]+=round(nearest,1);enemy[k]+=int(ed<=5)
 print(vid,len(seq),diff,hits,dist,enemy,flush=True)

