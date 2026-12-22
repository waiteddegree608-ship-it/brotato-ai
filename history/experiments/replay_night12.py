import cv2,glob,json,numpy as np,math
from takeover_backup.night12.dash_trial import CarbonVision
from takeover_backup.night12.carbon_vision import CarbonVision as Old
from cv_bot.carbon_planner import CarbonPlanner
cv2.setNumThreads(2)
for vid,log,t in [('025415','025405',610.1),('025415','025405',598.8),('024213','024213',543),('024213','024213',539),('021815','021806',596.5)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 js=list(map(json.loads,open(glob.glob('logs/*'+log+'.jsonl')[0],encoding='utf8')))
 stats=[j['stats'] for j in js if j.get('wave')==7 and j.get('action')=='go'][-1]
 vs=[Old(),CarbonVision()];ps=[CarbonPlanner(),CarbonPlanner()]
 for p in ps:p.set_combat_context(8,stats,6)
 dens=[];free=[];n=0;rev=[0,0];risk=[0,0]
 for i in range(96):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  if i%6==5:continue
  for v in vs:v.set_last_command(0.,0.)
  a,b=[v.analyze_640(f,t+i/24) for v in vs]
  a['input_lag']=b['input_lag']=.06
  x,y=a['player_grid'];prev=ps[0]._last_dir;ps[1]._last_dir=prev
  acts=[p.compute(d)[:2] for p,d in zip(ps,(a,b))]
  if a['chargers_g']!=b['chargers_g']:
   print(round(t+i/24,3),[list(map(round,k)) for k in b['chargers_g']],acts,flush=True);n+=1
  dens.append((a['enemy_count'],len(a['projs'])))
  def clear(u,v):
   xi,yi=round(x+u),round(y+v)
   if not(0<=xi<320 and 0<=yi<200):return 0
   return min(a['enemy_edt'][yi,xi],a['bullet_edt'][yi,xi])
  free.append(sum(min(clear(l*math.cos(r),l*math.sin(r)) for l in (10,20,30))>=8 for r in np.arange(8)*math.pi/4))
  for k,(u,v) in enumerate(acts):
   rev[k]+=int(u*prev[0]+v*prev[1]<-.5)
   risk[k]+=int(min(clear(l*u,l*v) for l in (5,10,15,20))<=5)
 print(vid,t,np.round(np.mean(dens,axis=0),1),np.round(np.mean(np.reshape(free,(4,20)),axis=1),1),n,rev,risk,flush=True)

