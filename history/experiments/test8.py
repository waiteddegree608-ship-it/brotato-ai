import glob,cv2,json,math,numpy as np,sys
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
cv2.setNumThreads(2)
c=cv2.VideoCapture(glob.glob('recordings/*224917*mp4')[0])
stats=json.loads(open(glob.glob('logs/*224917.jsonl')[0],encoding='utf8').readlines()[-1])['stats']
for start,end in [(567.3,569.1),(575.3,577.8)]:
 v=CarbonVision();p=CarbonPlanner();p.set_combat_context(8,stats,6)
 c.set(0,start*1000)
 for i in range(int((end-start)*24)):
  f=cv2.resize(c.read()[1],(640,400),interpolation=cv2.INTER_NEAREST)
  v.set_last_command(0.,0.);d=v.analyze_640(f,start+i/24);a,b,r=p.compute(d)
  x,y=d['player_grid'];ix,iy=round(x),round(y)
  hsv=cv2.cvtColor(f,cv2.COLOR_BGR2HSV)
  m=cv2.inRange(hsv,(0,95,38),(13,255,168))|cv2.inRange(hsv,(163,95,38),(180,255,168))
  cc=cv2.findContours(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
  red=[(int((xx+w/2)/2),int((yy+h/2)/2),int(cv2.contourArea(k))) for k in cc for xx,yy,w,h in [cv2.boundingRect(k)] if cv2.contourArea(k)>100 and yy>52 and math.hypot(xx/2-x,yy/2-y)<110]
  if d['brute_windups'] or 576.38<d['t']<576.75:print('%.2f'%d['t'],round(d['hp_ratio']*100),ix,iy,round(a),round(b),r[:6],[tuple(map(round,z[:2])) for z in d['brute_windups']],[tuple(map(round,z)) for z in d['chargers_g']])

