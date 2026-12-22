import glob,json,cv2,math,numpy as np,time
from takeover_backup.night34.vision import CarbonVision
from takeover_backup.night34.carbon_planner import CarbonPlanner as Old
from takeover_backup.night34.candidate import CarbonPlanner,_pursuit_cost
cv2.setNumThreads(1)
tiles=[];tim=[]; future=[];control=[]
for vid,log,w,t in [('074830','074822',11,674.9),('074830','074822',11,651.8),('073405','073356',11,706.15),('080358','080350',11,723.4),('081857','081848',11,729.95),('080358','080350',11,735.95),('071805','071757',11,694.7),('053952','053944',11,717.2),('055808','055759',11,745.9),('064448','064440',11,737.5),('002223','002214',11,753),('081857','081848',11,714.2),('062912','062904',9,512.35)]:
 js=list(map(json.loads,open(glob.glob('logs/*'+log+'.jsonl')[0],encoding='utf8')))
 stats=[j['stats'] for j in js if j.get('wave')==w-1 and j.get('action')=='go'][-1]
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 v=CarbonVision();a,b=Old(),CarbonPlanner()
 for p in (a,b):p.set_combat_context(w,stats,6)
 pending=[];rev=[0,0];risk=[0,0];diff=0;direct=[];far=det=legacy=0
 for i in range(96):
  ok,f=c.read()
  if not ok:break
  f=cv2.resize(f,(640,400),interpolation=0)
  v.set_last_command(0.,0.);d=v.analyze_640(f,t+i/24);x,y=d['player_grid']
  d['input_lag']=.035
  prev=[a._last_dir,b._last_dir]
  t0=time.perf_counter();u=a.compute(d);t1=time.perf_counter();z=b.compute(d);t2=time.perf_counter()
  tim.append([(t1-t0)*1000,(t2-t1)*1000])
  diff+=u[:2]!=z[:2]
  if w!=11:
   from takeover_backup.night34.candidate import _pursuers
   b._wave=11;b.pursuers=_pursuers(b,d,t+i/24);b._wave=w
  det+=bool(b.pursuers)
  far+=any(math.hypot(X,Y)>44 for X,Y,s in b.pursuers)
  legacy+=any(math.hypot(X+x-A,Y+y-B)<15 for X,Y,s in b.pursuers for A,B,*_ in d['chargers_g'])
  for start,paths,mins in pending[:]:
   for k,path in enumerate(paths):
    path[0]+=d['_pur_view'][1]+path[2]/24
    path[1]+=d['_pur_view'][2]+path[3]/24
    X,Y=round(path[0]),round(path[1])
    if 0<=X<320 and 0<=Y<200:mins[k]=min(mins[k],float(d['enemy_edt'][Y,X]),float(d['bullet_edt'][Y,X]))
   if i-start>=6:
    future.append(mins);pending.pop(0)
  if z[2]=='evade_pursuer':
   direct.append((i,len(d['projs'])))
   speed=72.5*(1+stats.get('速度',5)*.01)
   control.append(min(math.hypot(X,Y) for X,Y,S in b.pursuers))
   pending.append((i,[[x,y,dx*speed,dy*speed] for dx,dy,_ in (u,z)],[100,100]))
  if i%8==0 or z[2]=='evade_pursuer':
   for X,Y,s in b.pursuers:
    xx,yy=round(2*(X+x)),round(2*(Y+y))
    tile=f[yy-22:yy+22,xx-22:xx+22]
    if tile.shape==(44,44,3):tiles.append(tile.copy())
  for k,(dx,dy,_) in enumerate((u,z)):
   rev[k]+=int(dx*prev[k][0]+dy*prev[k][1]<-.5)
   risk[k]+=int(min(min(d[q][max(0,min(199,round(y+l*dy))),max(0,min(319,round(x+l*dx)))] for q in ('enemy_edt','bullet_edt')) for l in (5,10,15,20))<=5)
 print(vid,t,'det/far/legacy',det,far,legacy,'changed',diff,direct,'rev',rev,'risk',risk,flush=True)
print("mean future",np.mean(future,axis=0));print('dist',np.round(control),'future',np.round(future,1));print('ms',np.percentile(tim,[50,95],axis=0),'tiles',len(tiles))
if tiles: cv2.imwrite('tiles34.png',np.vstack([np.hstack(tiles[i:i+16]) for i in range(0,len(tiles)-15,16)]))
