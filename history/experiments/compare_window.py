import cv2,glob,json,math
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
from takeover_backup.v4.carbon_planner import CarbonPlanner as Old
cv2.setNumThreads(2)
c=cv2.VideoCapture(glob.glob('recordings/*230833*mp4')[0]);c.set(0,467000)
stats=json.loads(open(glob.glob('logs/*230827.jsonl')[0],encoding='utf8').readlines()[-1])['stats']
v=CarbonVision();ps=[Old(),CarbonPlanner()]
for p in ps:p.set_combat_context(8,stats,6)
prev=[(0,0)]*2;rev=[0,0];danger=[0,0]
for i in range(212):
 f=cv2.resize(c.read()[1],(640,400),interpolation=0)
 v.set_last_command(0.,0.);d=v.analyze_640(f,467+i/24);x,y=d['player_grid'];acts=[]
 for k,p in enumerate(ps):
  a,b,r=p.compute(d);acts.append((round(a),round(b)))
  rev[k]+=int(prev[k][0]*a+prev[k][1]*b<-.35);prev[k]=(a,b)
  danger[k]+=int(any(d['enemy_edt'][int(y+b*t),int(x+a*t)]<=4 or d['bullet_edt'][int(y+b*t),int(x+a*t)]<=4 for t in (4,8,12)))
 if i>=202 or acts[0]!=acts[1]:print(round(d['t'],3),acts)
print('reversals',rev,'immediate danger',danger)
