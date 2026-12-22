import sys,cv2,glob,json
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
v=CarbonVision();p=CarbonPlanner();c=cv2.VideoCapture(glob.glob('recordings/*030846.mp4')[0]);c.set(0,863000);p.set_combat_context(11,json.loads(open(glob.glob('logs/*030836.jsonl')[0],encoding='utf8').readlines()[-1])['stats'],6)
def trace(f,e,a):
 if f.f_code.co_name=='compute' and e=='line' and f.f_lineno==1446:
  z=f.f_locals;print(z['dx'],z['dy'],z['tag'],*[round(z[k]) for k in ('total','reflex_score','best_s2_score','mdp_gain','wall_pin_pen','boss_bonus')])
 return trace
for i in range(54):
 f=cv2.resize(c.read()[1],(640,400),interpolation=0);v.set_last_command(0.,0.);d=v.analyze_640(f,863+i/24);d['input_lag']=.055
 if i in (43,48):print(i,d['chargers_g']);sys.settrace(trace)
 act=p.compute(d);sys.settrace(None)
 if i>=40:print(i,act)
