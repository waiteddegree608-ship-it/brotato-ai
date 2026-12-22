from inspect48 import *
from holdout48 import holdout
from takeover_backup.night47.planner import CarbonPlanner as New
from takeover_backup.night47 import routes
import sys
def future(ds,i,a,last,speed,lag):
 x,y=ds[i][0]['player_grid']
 vals=[]; danger=[]
 for j in range(1,7):
    d=ds[i+j][0];cx,cy=d['_pur_view'][1:]
    x+=cx;y+=cy
    t=j/24
    tx=x+speed*(min(lag,t)*last[0]+max(t-lag,0)*a[0])
    ty=y+speed*(min(lag,t)*last[1]+max(t-lag,0)*a[1])
    if t-lag<.03:continue
    X,Y=max(0,min(319,round(tx))),max(0,min(199,round(ty)))
    ex,by=d['enemy_edt'][Y,X],d['bullet_edt'][Y,X]
    gap=min([99]+[math.hypot(xx+d['player_grid'][0]-tx,yy+d['player_grid'][1]-ty) for xx,yy,v in ds[i+j][2]])
    vals.append([ex,by,gap])
 return np.min(vals,0)
import math
def check(n,w,end):
 stats,ds=at(n,end)
 p=New();p.set_combat_context(w,stats,6)
 speed=72.5*(1+stats.get('速度',5)*.01)
 events=[];ms=[];rev=[0,0];num=0;oldlast=(0,0);calls=[];actual=logpts(n,w)
 for i,(d,old,purs) in enumerate(ds):
    last=p._last_dir;start=time.perf_counter()
    action=p.compute(d)
    ms.append((time.perf_counter()-start)*1000)
    if i<12:oldlast=old;continue
    rev[0]+=int(old[0]*oldlast[0]+old[1]*oldlast[1]<-.5)
    rev[1]+=int(action[0]*last[0]+action[1]*last[1]<-.5)
    if p.route_decision:
        nearest=min(actual,key=lambda x:abs(x[0]-d['t']))
        calls.append(dict(t=round(d['t'],3),old=direction(old),live=direction(nearest[3:5]) if abs(nearest[0]-d['t'])<.07 else None,**p.route_decision))
    if action[:2]!=old[:2]:
        num+=1
        if i+6<len(ds):
            events.append([future(ds,i,k,l,speed,d['input_lag']+.016) for k,l in ((old,oldlast),(action,last))])
    oldlast=old
 a=np.array(events).reshape(-1,2,3)
 return a,ms,rev,num,calls
def summ(a):
 return np.sum(a<[6.,5.,15.],axis=0).T.tolist(),np.sum((a<[6.,5.,15.]).any(2),axis=0).tolist()
def main(clips,name):
 rows=[];times=[];revs=[];details={}
 for n,w,end in clips:
    a,ms,rev,num,calls=check(n,w,end)
    rows.append(a);times.extend(ms);revs.append(rev)
    details[f'{n}-{end}']=calls
    print(n,end,len(calls),num,*summ(a),rev,flush=True)
 a=np.concatenate(rows,0)
 print('total changes with future',len(a),*summ(a),'rev',np.sum(revs,axis=0),'planner ms',np.round(np.percentile(times,[50,95]),2))
 (ROOT/(name+'.json')).write_text(json.dumps(details,indent=2),'utf8')
if __name__=='__main__':
 main(list(holdout()) if 'hold' in sys.argv else CLIPS,sys.argv[1])
