import cv2,glob,numpy as np,json
c=cv2.VideoCapture(glob.glob('recordings/*224917*mp4')[0])
print(c.get(7)/c.get(5))
ts=[567.6,568,568.25,568.45,568.6,568.8,569,570,572,574,575.5,576.5]
fs=[]
for t in ts:
 c.set(0,t*1000);f=cv2.resize(c.read()[1],(448,280));cv2.putText(f,str(t),(330,31),0,.55,(0,220,255));fs.append(f)
cv2.imwrite('last8.png',np.vstack([np.hstack(fs[i:i+3]) for i in range(0,len(ts),3)]))
for j in map(json.loads,open(glob.glob('logs/*224917.jsonl')[0],encoding='utf8')):
 if j['event']=='hp_drop' and j['wave']==8 and j['t']>568.5:
  for row in j['trail'][-24:]:print(*row[:7])
