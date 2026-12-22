import cv2,glob,json,numpy as np
c=cv2.VideoCapture(glob.glob('recordings/*223712*mp4')[0])
def frame(t):
 c.set(0,t*1000);return c.read()[1]
rows=[]
for j in map(json.loads,open('logs/carbon_run_20261220_223712.jsonl',encoding='utf8')):
 if j['event']=='upgrade' or j['event']=='shop' and j['wave']>=5:
  t=j['t'];f=frame(t+.7);f=f[250:399,:985] if j['event']=='upgrade' else f[132:210,:985]
  cv2.putText(f,str(int(t)),(0,28),0,.7,(0,220,255),2);rows.append(cv2.resize(f,(780,85)))
cv2.imwrite('choices.png',np.vstack(rows))
fs=[]
for t in np.arange(397,401,.25):
 f=cv2.resize(frame(t),(320,200));cv2.putText(f,str(t),(230,27),0,.5,(0,220,255));fs.append(f)
cv2.imwrite('death.png',np.vstack([np.hstack(fs[i:i+4]) for i in range(0,16,4)]))
