import cv2,numpy as np,time,glob
from takeover_backup.night47.carbon_vision import CarbonVision as Old
from takeover_backup.night47.vision import CarbonVision as New
cv2.setNumThreads(2)
def equal(a,b):
 if isinstance(a,np.ndarray):return np.array_equal(a,b)
 if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 return a==b
tot=[]
for vid,t in [('115918',426.),('114125',770.),('112107',805.7),('110201',899.75),('104000',911.5),('100911',436.7),('093851',742.),('101904',851.65),('104000',430.)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000)
 ps=[Old(),New()];times=[]
 for i in range(48):
  f=cv2.resize(c.read()[1],(640,400),interpolation=0)
  ds=[None,None];ts=[0.,0.]
  for k in (i%2,1-i%2):
   p=ps[k];p.set_last_command(0.,0.)
   start=time.perf_counter();ds[k]=p.analyze_640(f,t+i/24);ts[k]=1000*(time.perf_counter()-start)
  for key,val in ds[0].items():assert equal(val,ds[1][key]),(vid,i,key)
  times.append(ts)
 print(vid,t,'median/p95',np.percentile(times,[50,95],axis=0).round(2),flush=True);tot+=times
print('mean',np.mean(tot,axis=0));print(len(tot),np.percentile(tot,[50,95],axis=0))
