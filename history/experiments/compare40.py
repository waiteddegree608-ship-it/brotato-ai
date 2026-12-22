import glob,json,cv2,math,numpy as np
from cv_bot.carbon_vision import CarbonVision
from takeover_backup.night40.carbon_planner import CarbonPlanner
Old=CarbonPlanner
from takeover_backup.night40.trial import CarbonVision as Trial
cv2.setNumThreads(2)
for vid,log,w,t in [('095342','095333',8,534.1),('083416','083407',8,468.4),('085236','085227',8,578.8),('090805','090755',8,532.0),('092340','092331',8,555.1)]:
 js=list(map(json.loads,open(glob.glob('logs/*'+log+'.jsonl')[0],encoding='utf8')))
 stats=[j['stats'] for j in js if j.get('wave')==w-1 and j.get('action')=='go'][-1]
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 v=CarbonVision();trial=Trial();ps=[Old(),CarbonPlanner()]
 for p in ps:p.set_combat_context(w,stats,6)
 pending=[];future=[];rev=[0,0];risk=[0,0];diff=0;dens=[];near=[];free=[]
 for i in range(96):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  v.set_last_command(0.,0.);d=v.analyze_640(f,t+i/24);x,y=d['player_grid']
  trial.set_last_command(0.,0.);dt=trial.analyze_640(f,t+i/24)
  dt['input_lag']=d['input_lag']=.065
  dens.append((d['enemy_count'],len(d['projs'])))
  prev=[p._last_dir for p in ps]
  a,b=ps[0].compute(d)[:2],ps[1].compute(dt)[:2]
  diff+=int(a!=b)
  for start,paths,mins in pending[:]:
   for k,path in enumerate(paths):
    path[0]+=d['_pur_view'][1]+path[2]/24
    path[1]+=d['_pur_view'][2]+path[3]/24
    X,Y=round(path[0]),round(path[1])
    if 0<=X<320 and 0<=Y<200 and i-start>=2:
     for j,q in enumerate(('enemy_edt','bullet_edt')):
      mins[k][j]=min(mins[k][j],float(d[q][Y,X]))
   if i-start>=6:
    future.append(mins);pending.pop(0)
  if a!=b:
   print(i,round(x),round(y),np.round(a,2),np.round(b,2))
   speed=72.5*(1+stats.get('速度',5)*.01)
   pending.append((i,[[x+(prev[k][0]-dx)*speed*.065,y+(prev[k][1]-dy)*speed*.065,dx*speed,dy*speed] for k,(dx,dy) in enumerate((a,b))],[[60,60],[60,60]]))
  def clearance(u,v):
   xi,yi=round(x+u),round(y+v)
   if not (0<=xi<320 and 0<=yi<200):return 0
   return min(d['enemy_edt'][yi,xi],d['bullet_edt'][yi,xi])
  free.append(sum(min(clearance(l*math.cos(r),l*math.sin(r)) for l in (10,20,30))>=8 for r in np.arange(8)*math.pi/4))
  for k,(u,vv) in enumerate((a,b)):
   rev[k]+=int(u*prev[k][0]+vv*prev[k][1]<-.5)
   risk[k]+=int(min(clearance(l*u,l*vv) for l in (5,10,15,20))<=5)
 if future:print('future nearest mean',np.round(np.mean(np.min(future,axis=2),axis=0),1),'near enemy/bullet',np.sum(np.array(future)<6,axis=0))
 print(vid,t,'density',np.round(np.mean(dens,axis=0),1),'open',np.round(np.mean(np.reshape(free,(4,24)),axis=1),1),'changed',diff,'rev',rev,'risk',risk,flush=True)

