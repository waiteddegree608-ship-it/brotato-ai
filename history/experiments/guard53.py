"""Test short, one-sample coasting for an incoming dash that dropped out of the two tracks."""
from cache53 import *
from trace51 import heading
from test48 import future,summ
import math,sys
def build():
    src=(ROOT/'carbon_planner.py').read_text('utf8')
    src=src.replace('        self._last_charge = -10.', '        self._last_charge = -10.\n        self._dash_history = ()')
    needle='        t_now = float(percept.get("t", 0.0))'
    assert src.count(needle)==1
    src=src.replace(needle,needle+"""
        if self._wave == 8 and '_pur_view' in percept:
            measured = percept['chargers_g']
            _, mx, my = percept['_pur_view']
            missing = []
            for stamp, x0, y0, vx, vy in self._dash_history:
                dt = t_now - stamp
                if not 0. < dt <= .09:
                    continue
                x, y = x0 + mx + vx * dt, y0 + my + vy * dt
                if any(math.hypot(x - cx, y - cy) < 15 for cx, cy, _, _ in measured):
                    continue
                speed = math.hypot(vx, vy)
                rx, ry = pgx - x, pgy - y
                along = (rx*vx + ry*vy) / speed
                side = abs(rx*vy - ry*vx) / speed
                if 10 < along < 48 and side < 15:
                    missing.append((x, y, vx, vy))
            # Only original measurements may seed the following frame.
            self._dash_history = [(t_now, x, y, vx, vy) for x, y, vx, vy in measured
                                  if 140. <= math.hypot(vx, vy) <= 315.]
            if (missing and len(measured) < 2 and t_now >= self._iframe_until_t and hp_ratio >= self._prev_hp_ratio - .065
                    and enemy_edt[round(pgy), round(pgx)] >= 10):
                percept = dict(percept, chargers_g=list(measured) + missing)
        else:
            self._dash_history = ()
""")
    (ROOT/'testplanner.py').write_text(src,'utf8')
def check(n,w,end):
    from takeover_backup.night53.testplanner import CarbonPlanner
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
    clips=DEV if 'dev' in sys.argv else CHECK if 'check' in sys.argv else DEV+CHECK
    rows=[check(*clip) for clip in clips]
    print('total',sum(len(j['changed']) for j,m in rows),np.sum([j['rev'] for j,m in rows],axis=0),summ(np.concatenate([m for j,m in rows])))
    (ROOT/(sys.argv[1]+'.json')).write_text(json.dumps([j for j,m in rows],default=float,ensure_ascii=False),'utf8')
