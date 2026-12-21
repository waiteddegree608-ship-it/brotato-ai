from opening51 import *
import itertools
n=int(sys.argv[1])
js,v=read(n);assert js[-1]['event']=='end'
root=Path('takeover_backup')/f'night{n}';root.mkdir(exist_ok=True)
c=cv2.VideoCapture(str(v),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
for w,dur in [(2,27),(3,31),(4,35),(6,46),(9,61)]:
 go=next((x for x in js if x.get('action')=='go' and x['wave']==w-1),None)
 if not go:continue
 start=go['t']+1
 vis=CarbonVision()
 c.set(0,start*1000);rows=[]
 for i in range((dur+7)*24):
    if not c.grab():break
    if i%2:continue
    ok,f=c.retrieve()
    if not ok:break
    vis.set_last_command(0.,0.)
    if not vis.is_combat_frame(cv2.resize(f,(640,400),interpolation=0)):continue
    g,b=amount(f,136),amount(f,181)
    if g is not None:rows.append([round(start+i/24,3),g,b])
 if not rows:continue
 (root/f'hud{w}.json').write_text(json.dumps(rows),'utf8')
 print(w,rows[0],rows[-1],rows[-25] if len(rows)>24 else '-',max((round(a[-1][0]-a[0][0],2),k,a[0][0]) for k,g in itertools.groupby(rows,key=lambda x:x[1]) if (a:=list(g))),flush=True)
c.release()
