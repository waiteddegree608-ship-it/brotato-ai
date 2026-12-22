import cv2,numpy as np,time,glob,cProfile,pstats,sys,pickle
from cv_bot.carbon_vision import CarbonVision
from cv_bot.carbon_planner import CarbonPlanner
cv2.setNumThreads(2)
v=CarbonVision();p=CarbonPlanner()
c=cv2.VideoCapture(glob.glob('recordings/*'+sys.argv[1]+'*.mp4')[0])
fps=c.get(5);print(fps,c.get(7))
c.set(1,max(0,c.get(7)-fps*14))
a=[];out=[];prof=cProfile.Profile()
for i in range(int(fps*14)):
 ok,f=c.read()
 if not ok:break
 f=cv2.resize(f,(640,400),interpolation=cv2.INTER_NEAREST)
 if not v.is_combat_frame(f):continue
 v.set_last_command(0.,0.)
 prof.enable();t=time.perf_counter();d=v.analyze_640(f,100+i/fps);u=time.perf_counter();x,y,_=p.compute(d);w=time.perf_counter();prof.disable()
 a.append([(u-t)*1000,(w-u)*1000]);out.append((x,y,d['hp_ratio'],d['chargers_g']))
print(len(a),np.percentile(a,[50,95],axis=0),sum(bool(r[-1]) for r in out))
pickle.dump(out,open(sys.argv[2]+'.pkl','wb'))
pstats.Stats(prof).sort_stats('time').print_stats(16)
