"""Recover local action score splits for matched snapshots, not original real-time state."""
from inspect48 import *
from inspect48 import _DIRS_8
import sys,inspect
import takeover_backup.night47.carbon_planner as old
lineno=next(i for i,l in enumerate(inspect.getsource(old).splitlines(),1) if 'if total > best_total:' in l)
def measure(n,w,end,t):
    st,ds=at(n,end)
    i=min(range(len(ds)),key=lambda i:abs(ds[i][0]['t']-t))
    p=old.CarbonPlanner();p.set_combat_context(w,st,6)
    d,expected,ps=ds[i]
    p._last_dir=ds[i-1][1][:2];p._last_t=ds[i-1][0]['t'];p._prev_hp_ratio=ds[i-1][0]['hp_ratio']
    p._iframe_until_t=max([0.]+[ds[j][0]['t']+.25 for j in range(1,i) if ds[j][0]['hp_ratio']<ds[j-1][0]['hp_ratio']-.065])
    p._last_charge=max([-10.]+[u[0]['t'] for u in ds[:i] if u[0]['chargers_g']])
    fn=old._pursuers
    old._pursuers=lambda *a:ps
    rows={}
    keys='reflex_score best_s2_score mdp_gain rew_gain breakout_gain bd_escape_gain wall_pin_pen boss_bonus egg1_pen'.split()
    def watch(f,event,arg):
        if f.f_code.co_name!='compute':return None
        if event=='line' and f.f_lineno==lineno:
            q=f.f_locals
            if q['idx']>=0:
                vals=[round(float(q[k])) for k in keys]
                total=round(float(q['total']))
                rows[q['idx']]=[total,*vals,total-sum(vals),round(float(q['danger']),2) if q['lookahead'] else None]
        return watch
    try:
        sys.settrace(watch)
        ans=p.compute(d)
    finally:
        sys.settrace(None);old._pursuers=fn
    if direction(ans)!=direction(expected):return None
    return rows
if __name__=='__main__':
    items=json.loads((ROOT/'evidence.json').read_text('utf8'))
    out={};reasons=collections.Counter()
    for i,item in enumerate(items):
        q=item['candidate']
        if i in (6,11,12,13,14,15,16,17) or not q:continue
        r=measure(item['run'],item['w'],item['end'],q['t'])
        if not r:continue
        a,b=r[q['old']],r[q['best']]
        k=max(range(1,11),key=lambda j:a[j]-b[j])
        reasons[k]+=1
        out[item['run']]=dict(rows=r,main=k)
        time.sleep(.25)
    print(len(out),reasons)
    (ROOT/'scores.json').write_text(json.dumps(out),'utf8')
