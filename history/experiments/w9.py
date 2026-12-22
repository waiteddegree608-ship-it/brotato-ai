from opening51 import *
from collections import Counter
root=Path('takeover_backup/night57')
js,v=read(57)
assert js[-1]['event']=='end'
c=cv2.VideoCapture(str(v),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
vis=CarbonVision()
tiles=[]
for t in [528,534,541.738,545.083,549,553,557,561,565,569,573.768,576,579,582,585,587,616.5]:
 c.set(0,t*1000)
 ok,f=c.read()
 if not ok:continue
 small=cv2.resize(f,(640,400),interpolation=0)
 vis.set_last_command(0.,0.)
 if not vis.is_combat_frame(small):continue
 d=vis.analyze_640(small,t)
 x,y=d['player_grid'];drops=d['coins']+d['fruits']
 ds=[np.hypot(u*.5-x,v*.5-y) for u,v in drops]
 print(t,amount(f,136),amount(f,181),len(ds),sum(14<z<46 for z in ds),sum(46<=z<94 for z in ds),d['enemy_count'],round(d['enemy_edt'][round(y),round(x)]),len(d['projs']),len(d['chargers_g']),d['hp_ratio'])
 tile=cv2.resize(f,(384,240),interpolation=3)
 cv2.putText(tile,str(t),(6,230),0,.55,(255,255,255),1)
 tiles.append(tile)
while len(tiles)%3:tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(root/'w9.png'),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]))
