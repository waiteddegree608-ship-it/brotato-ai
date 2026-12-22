import numpy as np,time
from types import SimpleNamespace
from takeover_backup.night57.carbon_sweep import sweep
o=SimpleNamespace(_material_goal=None)
d=dict(t=1.,player_grid=(160.,100.),hp_ratio=.9,elites_g=[],projs=[],coins=[(430,200),(450,200),(470,200)],fruits=[],_pur_view=(None,0,0))
for k in ('enemy','spawn','bullet','aoe'):d[k+'_edt']=np.full((200,320),99.,np.float32)
def run():
 d['t']+=.025
 return sweep(o,d,(0,0),75.,(-130,130,-90,90),6,np.zeros(8))
a=run();print(a);assert a['direction']==0
assert run()['held']
for k in ('enemy','spawn','bullet','aoe'):
 f=d[k+'_edt'];f[80:120,175:182]=0
 r=run();assert not r or r['direction']!=0
 f[:]=99.
d['projs']=[(360,132,0,240)]
r=run();assert not r or r['direction']!=0
d['projs']=[]
d['hp_ratio']=.25;assert not run()
d['hp_ratio']=.95
d['coins']=[(u,v) for u in range(365,476,20) for v in range(120,280,20)]
ms=[]
for i in range(90):
 t=time.perf_counter();r=run();ms.append(1000*(time.perf_counter()-t))
print('PASS',np.percentile(ms,[50,95]))
