from opening51 import *
from collections import Counter
from takeover_backup.night57.trial import CarbonPlanner
from takeover_backup.night57.carbon_planner import CarbonPlanner as Old
import time
root=Path('takeover_backup/night57')
js,v=read(57)
assert js[-1]['event']=='end'
c=cv2.VideoCapture(str(v),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
vis=CarbonVision()
go=next(j for j in js if j.get('action')=='go' and j['wave']==8)
p=Old();q=CarbonPlanner()
for pl in p,q:pl.set_combat_context(9,go['stats'],6)
start=go['t']+1
c.set(0,start*1e3)
rows=[];stats=Counter();total=Counter();ms=[]
for i in range(24*66):
 if not c.grab():break
 if i%2:continue
 ok,f=c.retrieve()
 if not ok:break
 small=cv2.resize(f,(640,400),interpolation=0)
 vis.set_last_command(0.,0.)
 if not vis.is_combat_frame(small):continue
 t=start+i/24
 d=vis.analyze_640(small,t);d['input_lag']=.02631
 x,y=d['player_grid'];drops=d['coins']+d['fruits']
 ds=[np.hypot(u*.5-x,v*.5-y) for u,v in drops]
 near=sum(14<z<46 for z in ds);far=sum(46<=z<100 for z in ds)
 a=p.compute(d)
 s=time.perf_counter();b=q.compute(d);ms.append(1000*(time.perf_counter()-s))
 old=p.collect_decision or {};new=q.collect_decision or {}
 e=float(d['enemy_edt'][round(y),round(x)]);bl=float(d['bullet_edt'][round(y),round(x)])
 why=('close' if e<20 else 'shot' if bl<22 else 'charger' if d['chargers_g'] or d['brute_windups'] else 'reason:'+a[2] if a[2] not in ('orbit','pickup_gold','collect_lane') else 'no-nearby' if not near else 'many' if d['enemy_count']>24 else 'eligible')
 if len(ds)>=8 and not old:stats[why]+=1
 total[a[2]]+=1
 rows.append([round(t,3),amount(f,136),amount(f,181),len(ds),int(near),int(far),d['enemy_count'],round(e,1),round(bl,1),a[2],b[2],bool(new.get('sweep')),bool(new.get('held')),a[:2]!=b[:2],why])
c.release()
print(len(rows),stats,total,'ms',np.percentile(ms,[50,95]))
for i in range(0,len(rows),60):
 r=rows[i:i+60];g=[x[1] for x in r if x[1]!=None]
 print(r[0][0],(g[0],g[-1]) if g else None, np.round(np.mean([x[3:8] for x in r],0),1),np.sum([x[11:14] for x in r],0),Counter(x[14] for x in r).most_common(2))
(root/'timeline9.json').write_text(json.dumps(rows,default=float),'utf8')
