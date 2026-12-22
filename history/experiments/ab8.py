import cv2,json,glob,math,sys,numpy as np,time
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
from takeover_backup.v3.carbon_vision import CarbonVision as BaseVision
from takeover_backup.v3.carbon_planner import CarbonPlanner as BasePlanner
cv2.setNumThreads(2)
for run,wave,start,seconds in [('224917',8,566,11.3),('223712',7,393,6.5),('224917',7,429,5),('222025',10,625,4),('224917',3,118,4)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+run+'*mp4')[0]);c.set(0,start*1000)
 stats=next(j['stats'] for j in map(json.loads,open(glob.glob('logs/*'+('222016' if run=='222025' else run)+'.jsonl')[0],encoding='utf8')) if j.get('action')=='go' and j['wave']==wave-1)
 vs=[BaseVision(),CarbonVision()];ps=[BasePlanner(),CarbonPlanner()]
 for p in ps:p.set_combat_context(wave,stats,6)
 last=[None,None];times=[[],[]];jumps=[[],[]];count=alerts=changes=0;metrics=[[],[]]
 for i in range(int(seconds*24)):
  t=start+i/24;f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  if not vs[0].is_combat_frame(f):continue
  ds=[];acts=[];count+=1
  for k,(v,p) in enumerate(zip(vs,ps)):
   now=time.perf_counter();v.set_last_command(0.,0.);d=v.analyze_640(f,t);a,b,r=p.compute(d)
   times[k].append((time.perf_counter()-now)*1000);ds.append(d);acts.append((a,b))
   if last[k] is not None:jumps[k].append(math.dist(last[k],d['player_grid']))
   last[k]=d['player_grid']
  if ds[1]['brute_windups']:
   alerts+=1
   x,y=ds[1]['player_grid']
   for k,(a,b) in enumerate(acts):
    m=min(abs((x+16*a-wx)*uy-(y+16*b-wy)*ux) for wx,wy,ux,uy in ds[1]['brute_windups'])
    metrics[k].append(m)
  changes+=acts[0]!=acts[1]
 print(run,wave,count,'alerts',alerts,'changes',changes,'maxJump',[round(max(z),1) for z in jumps],'jumps>12',[sum(e>12 for e in z) for z in jumps],'ms',[round(np.median(z),1) for z in times],'side clearance',[round(np.mean(z),1) if z else '-' for z in metrics],flush=True)
