from clips48 import *
from takeover_backup.night47.carbon_planner import _DIRS_8
def direction(a):
 return int(round(np.arctan2(a[1],a[0])*4/np.pi))%8 if a[0] or a[1] else 8
DIRS='→↘↓↙←↖↑↗·'
def at(n,end):
 with cache(n,end).open('rb') as f:return pickle.load(f)
def logpts(n,w):
 js,v=read(n)
 a={r[0]:r for j in js if j.get('wave')==w for r in j.get('trail',[])}
 return [a[k] for k in sorted(a)]
def current(d,a):
 x,y=d['player_grid'];dx,dy=a[:2]
 u,v=round(x),round(y)
 return [round(min(99,d[g][v,u])) for g in ('enemy_edt','bullet_edt')]+[round(min(99,min(d[g][round(y+dy*l),round(x+dx*l)] for l in (5,10,15)))) for g in ('enemy_edt','bullet_edt')]
if __name__=='__main__':
 for n,w,end in CLIPS[:5]:
    if n not in [44,46,47]:continue
    logs=logpts(n,w)
    stats,ds=at(n,end)
    for i,(d,a,p) in enumerate(ds):
        t=d['t'];r=min(logs,key=lambda x:abs(x[0]-t))
        if n==44 and not 899<t<900 or n==46 and not 770.85<t<771.6 or n==47 and not 427.7<t<428.9:continue
        print('%.3f'%t,DIRS[direction(r[3:5])],DIRS[direction(a)],a[2].replace('dodge_',''),*current(d,a),len(d['projs']),d['slash_tele_count'],[(int(x),int(y)) for x,y,s in p],np.round(d['player_grid']).astype(int))
