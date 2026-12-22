from test48 import *
import cv_bot.carbon_planner as old
B=Path('takeover_backup/night48')
s=(B/'carbon_routes.py').read_text('utf8')
s=s.replace('    viable=(cost','''    # Price loss of lateral room only at a visually confirmed wall.
    # Preserve sudden dodges when already touching an enemy or red telegraph.
    left,top_bound,right,bottom_bound=d['bounds_grid']
    if enemy[y,x]>8 and bullet[y,x]>9 and not pursuers:
        for gap,walk in ((px-left,xx) if left>=2.5 else (999,None),
                         (right-px,-xx) if right<=317.5 else (999,None)):
            if gap < 72.:
                room=gap+walk
                loss=np.maximum(0.,np.minimum(48.,gap)-room)
                cost+=np.minimum(1.,loss.max(1)/24.)*.85
    viable=(cost''')
(B/'trial.py').write_text(s,'utf8')
(B/'planner.py').write_text((B/'carbon_planner.py').read_text('utf8').replace('from cv_bot import carbon_routes as routes','from takeover_backup.night48 import trial as routes'),'utf8')
from takeover_backup.night48.planner import CarbonPlanner as New
def run(n,w,end):
 js,v=read(n)
 st=next(j['stats'] for j in js if j.get('wave')==w-1 and j.get('action')=='go')
 speed=72.5*(1+st.get('速度',5)*.01)
 lag=__import__('statistics').median(x[9] for j in js if j.get('wave')==w for x in j.get('trail',[]))/1000
 c=cv2.VideoCapture(str(v));t=end-4.5;c.set(0,t*1000)
 p=old.CarbonPlanner();q=New();vis=CarbonVision()
 for pl in (p,q):pl.set_combat_context(w,st,6)
 ds=[];acts=[];revs=[0,0];dens=[];room=[];hits=[]
 for i in range(108):
    f=cv2.resize(c.read()[1],(640,400),interpolation=0)
    vis.set_last_command(0.,0.);d=vis.analyze_640(f,t+i/24)
    d['input_lag']=max(.01,lag-.006)
    last=(p._last_dir,q._last_dir)
    a,b=p.compute(d),q.compute(d);ds.append((d,a,p.pursuers))
    if i<12:continue
    x,y=d['player_grid'];e=d['enemy_edt'];r=d['bullet_edt']
    dens.append([d['enemy_count'],len(d['projs'])])
    x1,y1,x2,y2=d['bounds_grid']
    def check(u,v):
        for z in (8,16,24):
            X,Y=round(x+u*z),round(y+v*z)
            if not (x1+8<X<x2-8 and y1+8<Y<y2-8 and e[Y,X]>=8 and r[Y,X]>=6):return False
        return True
    room.append(sum(check(u,v) for u,v,_ in old._DIRS_8))
    for k,m in enumerate([a,b]):
        revs[k]+=int(m[0]*last[k][0]+m[1]*last[k][1]<-.5)
    if a[:2]!=b[:2]:acts.append((i,a,b,last))
 c.release()
 for i,a,b,last in acts:
    if i+6>=len(ds):continue
    pts=[future(ds,i,m,last[k],speed,lag+.01) for k,m in enumerate([a,b])]
    hits.append(pts)
    if n==48:print('changed',round(ds[i][0]['t'],3),DIRS[direction(a)],DIRS[direction(b)],np.round(pts,1).tolist())
 print('run',n,end,'density',np.round(np.mean(dens,axis=0),1),'exits',np.round(np.mean(np.reshape(room,(4,24)),axis=1),1),'changes',len(acts),'rev',revs,'near',summ(np.array(hits).reshape(-1,2,3)),flush=True)
for clip in [(48,9,624.816),(46,9,678.865),(26,9,516.342),(37,10,750.63),(44,11,901.92),(47,7,428.99)]:run(*clip)
