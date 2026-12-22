"""Isolated checks for approaches, exit paths and vetoes."""
import numpy as np, time, json
from takeover_backup.night56.carbon_heal import choose
def setup():
 d=dict(player_grid=(160.,100.), hp_ratio=.35, enemy_count=8, slash_tele_count=0, chargers_g=[],
        brute_windups=[],elites_g=[],aoe_rings_g=[],projs=[],input_lag=.04)
 for key in ('spawn_edt','bullet_edt','enemy_edt','aoe_edt'):
    d[key]=np.full((200,320),99.,np.float32)
 return d
def run(d,base=6,last=(0.,0.),bounds=(-130,130,-90,90),targets=((188.,100.),)):
 return choose(d,last,base,75.,bounds,np.zeros(8),targets)
d=setup()
r=run(d);assert r['direction']==0 and r['exits']>=2
print(json.dumps(r))
assert not run(d,base=0)
assert not run(d,last=(-1.,0.))
assert not run(d,bounds=(-130,29,-90,90))
assert not run(d,targets=())
assert not run(d,targets=((166.,100.),))
assert not run(d,targets=((235.,100.),))
for k,v in dict(hp_ratio=.99, slash_tele_count=1,enemy_count=20,chargers_g=[1],brute_windups=[1],elites_g=[1],aoe_rings_g=[1],projs=[(376,116,0,200)]).items():
 assert not run(dict(d,**{k:v})),k
for k in ('spawn_edt','bullet_edt','enemy_edt','aoe_edt'):
 f=setup();f[k][96:105,172:182]=0
 assert not run(f),k
f=setup();f['enemy_edt'][:,189:]=0;f['enemy_edt'][:99,184:]=0;f['enemy_edt'][102:,184:]=0
assert not run(f)
assert run(f,targets=((188.,100.),(182.,78.)))['direction']==7
ts=[]
for i in range(600):
 start=time.perf_counter();run(d);ts.append((time.perf_counter()-start)*1000)
print('PASS. Solver median / p95 ms, static case',np.percentile(ts,[50,95]))
