import cv2,numpy as np,glob,json,sys
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
cv2.setNumThreads(2)
c=cv2.VideoCapture(glob.glob('recordings/*223712*mp4')[0]);c.set(0,392000)
v=CarbonVision();p=CarbonPlanner()
p.set_combat_context(7,json.loads(open('logs/carbon_run_20261220_223712.jsonl',encoding='utf8').readlines()[-1])['stats'],6)
for i in range(180):
 f=cv2.resize(c.read()[1],(640,400),interpolation=cv2.INTER_NEAREST)
 v.set_last_command(0.,0.);d=v.analyze_640(f,392+i/24);a,b,r=p.compute(d)
 x,y=d['player_grid'];ix,iy=round(x),round(y)
 if i%6==0:print(round(d['t'],2),round(d['hp_ratio']*100),ix,iy,list(map(int,d['bounds_grid'])),round(d['enemy_edt'][iy,ix]),d['slash_tele_count'],round(a),round(b),r)
