from paths51 import *
from inspect48 import DIRS,direction,logpts
from takeover_backup.night51 import carbon_breakout as br
from test48 import future,summ
from types import SimpleNamespace
import sys, math

def run(n,w,end,full=False):
 stats,ds=at(n,end)
 speed=max(58.,min(115.,72.5*(1+stats.get('速度',5)*.01)))
 hp=max(20.,stats.get("最大生命值",35))
 damage=(7.5+w*1.15)*1.35/(1.+max(0.,stats.get('护甲',0))/15.)
 ctx=SimpleNamespace(_exit_goal=None)
 oldlast=newlast=(0.,0.)
 prev=1.;until=-1.;rev=[0,0];mm=[];changed=[];times=[];dens=[];exits=[];actions=[]
 if full:
    from takeover_backup.night51.combat import CarbonPlanner
    p=CarbonPlanner();p.set_combat_context(w,stats,6)
 for i,(d,a,threats) in enumerate(ds):
    x,y=d['player_grid']
    u,v,r,b=d['bounds_grid']
    if y>114.:b=min(b,181.)
    limits=(min(0.,(u+10.2 if u>=2.5 else 10.5 if x<145 else 2)-x),
            max(0.,(r-10.2 if r<=317.5 else 319-10.5 if x>175 else 317)-x),
            min(0.,(v+10.2 if v>=13 else 20 if y<88 else 11)-y),
            max(0.,(b-10.5 if b<=186.5 else 170.5 if y>112 else 188)-y))
    h=d['hp_ratio'];t=d['t'];base=direction(a)
    if h<prev-.065:until=t+.25
    if h>prev+.28:until=-1.
    prev=h
    start=time.perf_counter()
    if full:
        alt=p.compute(d);decision=p.breakout_decision
    else:
        decision=br.steer(ctx,d,base,newlast,speed,limits,threats,h>=.48 and h*hp>=1.65*damage,max(0.,until-t)) if base<8 else None
        alt=br._D[decision['legs'][0]] if decision else a
    times.append((time.perf_counter()-start)*1000)
    if i>=12:
        rev[0]+=int(oldlast[0]*a[0]+oldlast[1]*a[1]<-.5)
        rev[1]+=int(newlast[0]*alt[0]+newlast[1]*alt[1]<-.5)
        dens.append([d['enemy_count'],len(d['projs'])])
        def clear(dx,dy):
            for z in (8,16,24):
                X,Y=round(x+dx*z),round(y+dy*z)
                if not (u+8<X<r-8 and v+8<Y<b-8 and d['enemy_edt'][Y,X]>=8 and d['bullet_edt'][Y,X]>=6):return False
            return True
        exits.append(sum(clear(*vec) for vec in br._D))
        if direction(a)!=direction(alt):
            pts=None
            if i+6<len(ds):
                pts=[future(ds,i,m,l,speed,d['input_lag']+.016) for m,l in ((a,oldlast),(alt,newlast))]
                mm.append(pts)
            changed.append((round(t,3),DIRS[base]+DIRS[direction(alt)],decision,None if pts is None else np.round(pts,1).tolist()))
        actions.append((round(t,3),direction(a),direction(alt),decision))
    oldlast,newlast=a,alt
 m=np.array(mm).reshape(-1,2,3)
 print(n,end,len(changed),rev,summ(m),np.round(np.mean(dens,axis=0),1),np.round(np.mean(np.reshape(exits,(4,24)),axis=1),1),np.round(np.percentile(times,[50,95]),2),flush=True)
 if n==51 and end>890:
    for t,dirs,detail,pts in changed:
        print(t,dirs,detail['legs'] if detail else '-',detail['target'] if detail else '-',pts)
 return dict(n=n,end=end,changed=changed,rev=rev,near=summ(m),actions=actions),m
if __name__=='__main__':
 clips=BASE if 'dev' in sys.argv else CHECK if 'check' in sys.argv else BASE+CHECK
 results=[run(*clip,full='full' in sys.argv) for clip in clips]
 print('total',sum(len(j['changed']) for j,m in results),np.sum([j['rev'] for j,m in results],axis=0),summ(np.concatenate([m for j,m in results])))
 (ROOT/(sys.argv[1]+'.json')).write_text(json.dumps([j for j,m in results],ensure_ascii=False,default=float),'utf8')

