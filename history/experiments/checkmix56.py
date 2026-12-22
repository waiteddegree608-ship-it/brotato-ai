from takeover_backup.night56.mix_collect import lane,egg_lane
from takeover_backup.night56.mix_shop import CarbonShopBrain
import numpy as np
d=dict(player_grid=(160.,100.), hp_ratio=.9, enemy_count=12, slash_tele_count=0, chargers_g=[],
        brute_windups=[],elites_g=[],aoe_rings_g=[],projs=[],input_lag=.04,coins=[(380,200)],eggs_g=[(225.,100.)])
for key in ('spawn_edt','bullet_edt','enemy_edt','aoe_edt'):
 d[key]=np.full((200,320),99.,np.float32)
lim=(-130,130,-90,90)
def get(**kw):return lane(dict(d,**kw),6,(0,0),75.,lim,6,np.zeros(8))
assert get()['direction']==0
assert get(projs=[(50,50,0,0)])
assert not get(projs=[(370,110,0,240)])
for k,v in dict(hp_ratio=.45,slash_tele_count=1,chargers_g=[1],brute_windups=[1],elites_g=[1],aoe_rings_g=[1]).items():assert not get(**{k:v})
def egg(**kw):return egg_lane(dict(d,**kw),75.,lim,np.zeros(8),(0,-1),(0,0))
assert egg()==0 and egg(projs=[(370,110,0,240)]) is None
assert egg(eggs_g=[(191,100)]) is None
s=CarbonShopBrain.__new__(CarbonShopBrain);s.reset_run()
v=[s.score_stat_modifiers('+6%速度',9,{'速度':k}) for k in (6,15,19,26)]
print(v)
assert v[0]>v[1]>v[2]>v[3]
print('PASS')
