from paths51 import at, BASE, CHECK
from cv_bot.carbon_planner import CarbonPlanner
from inspect48 import direction
from pathlib import Path
import json
refs=json.loads(Path('takeover_backup/night51/integrated.json').read_text('utf8'))
assert len(refs)==len(BASE+CHECK)
total=0
for (n,w,end),ref in zip(BASE+CHECK,refs):
    stats, ds=at(n,end)
    p=CarbonPlanner()
    p.set_combat_context(w,stats,6)
    assert len(ds)==108
    for i,(d,old,pr) in enumerate(ds):
        act=p.compute(d)
        if i>=12:
            expected=ref['actions'][i-12]
            assert direction(act)==expected[2] and p.breakout_decision==expected[3],(n,end,i)
            total+=int(p.breakout_decision is not None)
        json.dumps([p.breakout_decision,p.route_decision,p.collect_decision],allow_nan=False)
    p.reset()
    assert not p._exit_goal and not p.breakout_decision and not p.collect_decision
    if n==51:
        for wave in (4,7,9,10,13,17,19,20):
            p.reset()
            p.set_combat_context(wave,stats,6)
            for d,_,_ in ds[50:54]:
                p.compute(d)
                assert not p.breakout_decision and not p.collect_decision and not p._exit_goal
    print('ok',n,end,flush=True)
print('Planner results match, JSON and resets OK. Changed directly:',total)
