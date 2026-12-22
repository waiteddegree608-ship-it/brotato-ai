from cache53 import *
from extra53 import EXTRA
from trace51 import heading
from takeover_backup.night53.candidate import CarbonPlanner
from math import hypot
def check():
    refs=sum([json.loads((ROOT/(s+'.json')).read_text('utf8')) for s in ('guard','extra')],[])
    assert len(refs)==len(DEV+CHECK+EXTRA)
    total=0
    for ref,(n,w,end) in zip(refs,DEV+CHECK+EXTRA):
        assert ref['n']==n and ref['end']==end
        stats,ds=at(n,end)
        p=CarbonPlanner();p.set_combat_context(8,stats,6)
        edits=[]; visits=0
        for i,(d,a,_) in enumerate(ds):
            orig=list(d['chargers_g'])
            b=p.compute(d)
            assert list(d['chargers_g'])==orig
            if p.coasted_dashes:
                visits+=1
                json.dumps(p.coasted_dashes,allow_nan=False,default=float)
                assert len(orig)<2 and d['t']>=p._iframe_until_t and i>0
                assert d['t']-ds[i-1][0]['t'] <= .09
            if i>=12 and a[:2]!=b[:2]:
                edits.append([round(d['t'],3),heading([0,0,0,*a])+heading([0,0,0,*b])])
        assert edits==[x[:2] for x in ref['changed']],(ref['n'],edits)
        total+=visits
        p.reset()
        assert not p._dash_history and not p.coasted_dashes
        if n==53:
            for w in (3,7,9,11,12,17,19,20):
                p.reset();p.set_combat_context(w,stats,6)
                for d,_,_ in ds[-6:]:
                    p.compute(d)
                    assert not p._dash_history and not p.coasted_dashes
    print('Verified clips',len(refs),'track retention frames including warmup',total)
if __name__=='__main__':check()
