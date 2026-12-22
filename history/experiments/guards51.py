"""Synthetic acceptance cases. No game access."""
import numpy as np
from takeover_backup.night51.carbon_collect import lane
from opening51 import amount
import cv2
import time
def frame():
    d=dict(hp_ratio=1.,player_grid=(160.,100.),coins=[(384,200),(398,206)],projs=[],chargers_g=[],
           enemy_count=2,slash_tele_count=0,brute_windups=[],elites_g=[],aoe_rings_g=[])
    for k in ['enemy_edt','bullet_edt','spawn_edt','aoe_edt']:
        d[k]=np.ones((200,320))*100
    return d
def go(d,w=2,last=(0.,0.),limits=(-145,145,-80,80)):
    return lane(d,w,last,73,limits,6,np.array([0,0,0,0,0,0,2000,0]))
d=frame()
assert go(d)['direction']==0
assert not go(d,10)
assert not go(d,last=(-1,0))
assert not go(d,limits=(-120,24,-75,70))
for k,val in dict(hp_ratio=.5,brute_windups=[1],chargers_g=[1],slash_tele_count=1,
                  aoe_rings_g=[1],elites_g=[1],enemy_count=20,projs=[1],coins=[(332,198)]).items():
    assert not go(dict(d,**{k:val})),k
for k in ['enemy_edt','bullet_edt','spawn_edt','aoe_edt']:
    d=frame()
    d[k][97:104,178:184]=0
    assert not go(d),k
tiles=cv2.imread('bank50.png')
for i,pair in enumerate([(68,46),(141,85),(230,89),(208,100),(206,55),(234,399),(295,584),(415,674)]):
    x=225+(i%2)*450;y=(i//2)*210
    f=tiles[y:y+210,x:x+225]
    assert (amount(f,136),amount(f,181))==pair
print('OK: pickup path, nine dynamic gates, four fields, wall, reversal, late wave, HUD calibration')

