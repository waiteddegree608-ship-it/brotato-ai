import glob,json,cv2,math,numpy as np
from cv_bot.carbon_vision import CarbonVision
from takeover_backup.night44.carbon_planner import CarbonPlanner
Old=CarbonPlanner
from takeover_backup.night44.trial import CarbonPlanner
cv2.setNumThreads(2)
tiles=[]
for vid,log,w,t in [('110201','110151',11,897.94),('104000','103950',11,910.12),('101904','101855',11,851.66),('101904','101855',11,840.),('081857','081848',11,729.95),('080358','080350',11,735.95),('071805','071757',11,694.7),('064448','064440',11,737.5),('062912','062904',9,512.35)]:
 js=list(map(json.loads,open(glob.glob('logs/*'+log+'.jsonl')[0],encoding='utf8')))
 stats=[j['stats'] for j in js if j.get('wave')==w-1 and j.get('action')=='go'][-1]
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 v=CarbonVision();ps=[Old(),CarbonPlanner()]
 for p in ps:p.set_combat_context(w,stats,6)
 count=[0,0];pending=[];future=[];rev=[0,0];risk=[0,0];diff=0;dens=[];near=[];free=[]
 for i in range(96):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  v.set_last_command(0.,0.);d=v.analyze_640(f,t+i/24);x,y=d['player_grid']
  d['input_lag']=.065
  dens.append((d['enemy_count'],len(d['projs'])))
  prev=[p._last_dir for p in ps]
  a,b=[p.compute(d)[:2] for p in ps]
  if w==9:
   from takeover_backup.night44.trial import _pursuers
   ps[1]._wave=11;ps[1].pursuers=_pursuers(ps[1],d,t+i/24);ps[1]._wave=w
  for k,p in enumerate(ps):count[k]+=int(bool(p.pursuers))
  for X,Y,S in ps[1].pursuers:
   if not any(math.hypot(X-A,Y-B)<8 for A,B,V in ps[0].pursuers):
    xx,yy=round(2*(X+x)),round(2*(Y+y));tile=f[yy-22:yy+22,xx-22:xx+22]
    if tile.shape==(44,44,3):tiles.append(tile.copy())
  if a!=b: print(i,round(x),round(y),np.round(a,2),np.round(b,2))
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
 print(vid,t,count,len(tiles),'density',np.round(np.mean(dens,axis=0),1),'open',np.round(np.mean(np.reshape(free,(4,24)),axis=1),1),'changed',diff,'rev',rev,'risk',risk,flush=True)


if tiles:
 while len(tiles)%16:tiles.append(np.zeros_like(tiles[0]))
 cv2.imwrite('added44.png',np.vstack([np.hstack(tiles[i:i+16]) for i in range(0,len(tiles),16)]))
