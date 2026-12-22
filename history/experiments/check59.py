from takeover_backup.night59 import routes as new,carbon_routes as old
import numpy as np
from types import SimpleNamespace
from takeover_backup.night59.trial import CarbonPlanner
from takeover_backup.night59.shop import CarbonShopBrain
speed=84.;limits=(-17.,276.,-92.,75.)
d=dict(player_grid=(27.,102.),slash_tele_count=0,input_lag=.03,projs=[(510.,300.,0.,0.)]*14,chargers_g=[])
for key in ('enemy_edt','bullet_edt','aoe_edt'):d[key]=np.full((200,320),99.,np.float32)
d['enemy_edt'][102,27]=24.
def test(w,k,ref=False):
 args=(d,(0.,0.),speed,limits,[],k,np.zeros(8))
 return old.choose(*args) if ref else new.choose(*args,wave=w)
xx=np.clip(new._X*speed,*limits[:2]);yy=np.clip(new._Y*speed,*limits[2:])
blocked=np.hypot(xx[:,6]-xx[:,2],yy[:,6]-yy[:,2]) < .115*speed
print('blocked',int(blocked.sum()),'of',len(blocked))
assert blocked.any() and not blocked[:15].any()
assert test(15,0)==(0,None)
d['aoe_edt'][96:109,36:67]=0
print('area test',test(15,0),test(15,0,True))
assert test(15,0)[0]!=0
for w in [6,9,11,12,14,16,17,19,20]:
 for k in range(8):assert test(w,k)==test(w,k,True)
d['projs']=d['projs'][:11]
for k in range(8):assert test(15,k)==test(15,k,True)
print('PASS')
