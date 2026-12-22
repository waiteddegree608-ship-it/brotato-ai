"""Match commands and frames conservatively. No inference from invisible world or future AI play."""
from test48 import *
from inspect48 import _DIRS_8
import html,base64
labels={'orbit':'巡航','dodge_enemy':'避怪','dodge_bullet':'避弹','evade_pursuer':'避追猎','sidestep_brute':'横移避冲刺','seek_fruit':'寻果','boss_kite':'绕精英','avoid_spawn':'避出生点','iframe_breach':'受击突围','kill_clear':'清怪','pickup_gold':'拾取','avoid_aoe':'避范围攻击'}
def analyze(n,w,end):
    js,v=read(n);a=logpts(n,w)
    stats,ds=at(n,end)
    speed=72.5*(1+stats.get('速度',5)*.01)
    cases=[];free=[];crowd=[];scoreboard=[]
    for i,(d,b,purs) in enumerate(ds):
        t=d['t'];px,py=d['player_grid'];x,y=map(round,(px,py))
        if i<12:continue
        crowd.append([d['enemy_count'],len(d['projs']),bool(purs)])
        x1,y1,x2,y2=d['bounds_grid']
        def path(u,v):
            for l in (8,16,24):
                X,Y=round(px+l*u),round(py+l*v)
                if not (x1+8<X<x2-8 and y1+8<Y<y2-8 and d['enemy_edt'][Y,X]>=8 and d['bullet_edt'][Y,X]>=6):return False
            return True
        open_now=[path(u,v) for u,v,_ in _DIRS_8]
        free.append(sum(open_now))
        if i+6>=len(ds):continue
        j=min(range(len(a)),key=lambda j:abs(a[j][0]-t));r=a[j]
        if j==0 or abs(r[0]-t)>.04 or math.hypot(r[1]-px,r[2]-py)>6 or r[0]-a[j-1][0]>.1:continue
        old=direction(r[3:5]);prev=direction(a[j-1][3:5])
        if old==8:continue
        lag=min(.11,r[9]*.001+.01)
        # The eight headings share the same logged initial direction.
        clearance=np.array([future(ds,i,move,a[j-1][3:5],speed,lag) for move in _DIRS_8])
        gap=np.min(clearance-[6,5,15],axis=1)
        choices=[k for k in range(8) if open_now[k] and gap[k]>=3]
        if not choices or gap[old]>=0:continue
        best=max(choices,key=lambda k:gap[k])
        risk=['怪群','弹幕或红刃','追猎'][int(np.argmin(clearance[old]-[6,5,15]))]
        same=old==direction(b)
        # Avoid singling out a half-frame glitch when judging live commands.
        held=sum(max(0.,min(z[0],t+.16)-max(h[0],t)) for h,z in zip(a[j:j+8],a[j+1:j+9]) if direction(h[3:5])==old)
        cases.append(dict(t=round(t,3),log=r[0],old=old,prev=prev,best=best,risk=risk,reason=labels.get(r[5],r[5]),free=sum(open_now),x=x,y=y,lag=round(lag*1000),align=same,held=round(held,3),gap=[round(float(e),1) for e in gap],hp=r[6],tracked=len(purs),slash=d['slash_tele_count']))
    strongest=[q for q in cases if q['align'] and q['held']>=.075]
    row=next(j for j in js if j['event']=='performance' and j['wave']==w) if any(j['event']=='performance' and j['wave']==w for j in js) else {}
    m=re.search('击杀者[ :：]*([^ 重新]+)',js[-1].get('text',''))
    return dict(run=n,w=w,end=end,killer=m[1] if m else '不明',video=v.name,fp=row.get('fps'),loss=[(j['t'],j['before'],j['after']) for j in js if j['event']=='hp_drop' and j['wave']==w],space=np.round(np.mean(np.reshape(free,(4,24)),axis=1),1).tolist(),crowd=np.round(np.mean(crowd,axis=0),2).tolist(),candidate=strongest[0] if strongest else None,all=cases)
if __name__=='__main__':
 out=[]
 for clip in CLIPS+list(holdout()):
    item=analyze(*clip);out.append(item)
    print(clip, item['space'],item['crowd'],len(item['all']),item['candidate'] and item['candidate']['t'],flush=True)
 (ROOT/'evidence.json').write_text(json.dumps(out,ensure_ascii=False),'utf8')
