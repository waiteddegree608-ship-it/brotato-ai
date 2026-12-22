from audit48 import read
from pathlib import Path
import cv2,math,sys
from takeover_backup.night54.carbon_vision import CarbonVision
root=Path('takeover_backup/night54')
cv2.setNumThreads(2)
def clip(n,end):
 js,v=read(n);c=cv2.VideoCapture(str(v),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
 c.set(0,(end-3)*1000);a=CarbonVision()
 rows=[]
 for i in range(72):
    t=end-3+i/24
    ok,f=c.read()
    if not ok:break
    a.set_last_command(0.,0.)
    a.analyze_640(cv2.resize(f,(640,400),interpolation=0),t-.020)
    a.set_last_command(0.,0.)
    d=a.analyze_640(cv2.resize(f,(640,400),interpolation=0),t)
    x,y=d['player_grid']
    jump=math.dist((x,y),rows[-1][1:3]) if rows else 0
    rows.append((round(t,3),round(x),round(y),a._lost_frames,int(jump),d['enemy_count'],len(d['projs'])))
 c.release()
 print(n,end,'mean',*[round(sum(z[k] for z in rows)/len(rows),1) for k in (5,6)],'jumps',[r[:5] for r in rows if r[4]>20],flush=True)
 if False:print([z[:5] for z in rows[-16:]],flush=True)
if __name__=='__main__':
 for c in [(54,773.96),(54,763.25),(51,893.05),(50,787.25)]:clip(*c)
