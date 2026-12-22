import glob,json,cv2,math,numpy as np
from cv_bot.carbon_vision import CarbonVision
from takeover_backup.night30.carbon_planner import CarbonPlanner
Old=CarbonPlanner
from takeover_backup.night30.trial import CarbonPlanner
cv2.setNumThreads(2)
for vid,log,w,t in [('073405','073356',11,706.15),('073405','073356',11,695.8),('073405','073356',11,689.2),('064448','064440',12,825.75),('070307','070258',11,722.55),('050935','050924',11,710.6),('052310','052301',11,639.5),('045324','045316',11,697.8)]:
 js=list(map(json.loads,open(glob.glob('logs/*'+log+'.jsonl')[0],encoding='utf8')))
 stats=[j['stats'] for j in js if j.get('wave')==w-1 and j.get('action')=='go'][-1]
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 v=CarbonVision();ps=[Old(),CarbonPlanner()]
 for p in ps:p.set_combat_context(w,stats,6)
 rev=[0,0];risk=[0,0];diff=0;dens=[];near=[];free=[]
 for i in range(96):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  v.set_last_command(0.,0.);d=v.analyze_640(f,t+i/24);x,y=d['player_grid']
  d['input_lag']=.06 if w==8 or vid=="021815" else .035
  dens.append((d['enemy_count'],len(d['projs'])))
  prev=[p._last_dir for p in ps]
  a,b=[p.compute(d)[:2] for p in ps]
  diff+=int(a!=b)
  def clearance(u,v):
   xi,yi=round(x+u),round(y+v)
   if not (0<=xi<320 and 0<=yi<200):return 0
   return min(d['enemy_edt'][yi,xi],d['bullet_edt'][yi,xi])
  free.append(sum(min(clearance(l*math.cos(r),l*math.sin(r)) for l in (10,20,30))>=8 for r in np.arange(8)*math.pi/4))
  for k,(u,vv) in enumerate((a,b)):
   rev[k]+=int(u*prev[k][0]+vv*prev[k][1]<-.5)
   risk[k]+=int(min(clearance(l*u,l*vv) for l in (5,10,15,20))<=5)
 print(vid,t,'density',np.round(np.mean(dens,axis=0),1),'open',np.round(np.mean(np.reshape(free,(4,24)),axis=1),1),'changed',diff,'rev',rev,'risk',risk,flush=True)

