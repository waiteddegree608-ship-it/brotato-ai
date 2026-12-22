"""Sensitivity of wave 8 planning to head-on dash speed error. Fixed-video comparison."""
from cache52 import *
from trace51 import heading
from test48 import future,summ
import sys,math
def build():
    src=(ROOT/'carbon_planner.py').read_text('utf8')
    needle='                reflex_score += chg_pen'
    assert src.count(needle)==1
    src=src.replace(needle,'''                if self._wave == 8 and idx != -1 and not in_iframes:
                    # Dash speed can be a low estimate at onset. Evaluate the
                    # same observed ray at a second speed and include key delay.
                    lead = min(.1,lag+.016)
                    for cx,cy,vx,vy in chargers_g:
                        sp = math.hypot(vx,vy)
                        if not 100. <= sp < 235.:
                            continue
                        u,v = vx/sp,vy/sp
                        ax,ay = pgx-cx,pgy-cy
                        ahead,side = ax*u+ay*v,ax*v-ay*u
                        if not 20. < ahead < 76. or abs(side)>15.:
                            continue
                        faster = min(255.,sp*1.45)
                        px = min(clamp_x2,max(clamp_x1,pgx+self._last_dir[0]*speed_g*lead))
                        py = min(clamp_y2,max(clamp_y1,pgy+self._last_dir[1]*speed_g*lead))
                        rx,ry = px-cx-u*faster*lead,py-cy-v*faster*lead
                        dvx,dvy = dx*speed_g-u*faster,dy*speed_g-v*faster
                        tau = max(0.,min(.33,-(rx*dvx+ry*dvy)/(dvx*dvx+dvy*dvy+1e-6)))
                        if tau < .04:
                            continue
                        miss = math.hypot(rx+tau*dvx,ry+tau*dvy)
                        if miss<17.:
                            chg_pen -= 4300.*(17.-miss)
                            hit_chg = True
''' +needle)
    (ROOT/'testplanner.py').write_text(src,'utf8')
def check(n,w,end):
    from takeover_backup.night52.testplanner import CarbonPlanner
    stats,ds=at(n,end)
    speed=72.5*(1+.01*stats.get('速度',5))
    p=CarbonPlanner();p.set_combat_context(w,stats,6)
    old=new=(0.,0.);revs=[0,0];edits=[];mm=[];na=[];density=[];exits=[]
    for i,(d,a,_) in enumerate(ds):
        b=p.compute(d)
        if i>=12:
            density.append([d['enemy_count'],len(d['projs']),int(bool(d['chargers_g']))])
            x,y=d["player_grid"];u,v,r,h=d['bounds_grid']
            vec=[(math.cos(t*math.pi/4),math.sin(t*math.pi/4)) for t in range(8)]
            def clear(dx,dy):
                for step in (8,16,24):
                    X,Y=round(x+dx*step),round(y+dy*step)
                    if not(u+8<X<r-8 and v+8<Y<h-8 and d['enemy_edt'][Y,X]>=8 and d['bullet_edt'][Y,X]>=6):return False
                return True
            exits.append(sum(clear(*a0) for a0 in vec))
            for j,(k,z) in enumerate(((old,a),(new,b))):
                revs[j]+=int(k[0]*z[0]+k[1]*z[1]<-.5)
            if a[:2]!=b[:2]:
                pts=None
                if i+6<len(ds):
                    pts=[future(ds,i,m,l,speed,d['input_lag']+.016) for m,l in ((a,old),(b,new))]
                    mm.append(pts)
                display=lambda v:heading([0,0,0,*v])
                edits.append([round(d['t'],3),display(a)+display(b),None if pts is None else np.round(pts,1).tolist()])
        old,new=a,b
    m=np.asarray(mm).reshape(-1,2,3)
    print(n,end,len(edits),revs,summ(m)[1],np.round(np.mean(density,0),2),np.round(np.mean(np.reshape(exits,(4,24)),1),1),flush=True)
    return dict(n=n,end=end,changed=edits,rev=revs,near=summ(m),density=density,exits=exits),m
if __name__=='__main__':
    build()
    clips=DEV if 'dev' in sys.argv else CHECK
    rows=[check(*clip) for clip in clips]
    print('total',sum(len(j['changed']) for j,m in rows),np.sum([j['rev'] for j,m in rows],axis=0),summ(np.concatenate([m for j,m in rows])))
    (ROOT/(sys.argv[1]+'.json')).write_text(json.dumps([j for j,m in rows],default=float,ensure_ascii=False),'utf8')
