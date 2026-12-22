"""Additional checks on camera occlusion around previously logged W11 hits."""
from test_collect51 import *
from takeover_backup.night50.trial import CarbonPlanner as Candidate

def sample(n,trigger):
    js,vid=read(n)
    wave=11
    go=next(e for e in js if e.get('action')=='go' and e['wave']==10)
    t=trigger-1.5
    stats=go['stats']
    speed=72.5*(1+.01*stats.get('速度',5))
    tr=[r for e in js if e.get('wave')==wave for r in e.get('trail',[]) if abs(r[0]-trigger)<1.5]
    lag=statistics.median(r[9] for r in tr)*.001-.006 if tr and len(tr[0])>9 else .04
    c=cv2.VideoCapture(str(vid),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    c.set(0,t*1000)
    v=CarbonVision();p=Old();q=Candidate()
    for pl in p,q:pl.set_combat_context(wave,stats,6)
    ds=[];acts=[];rev=[0,0];ev=[]
    for i in range(48):
        ok,f=c.read()
        if not ok:break
        f=cv2.resize(f,(640,400),interpolation=0)
        v.set_last_command(0.,0.)
        d=v.analyze_640(f,t+i/24);d['input_lag']=lag
        last=p._last_dir,q._last_dir
        a,b=p.compute(d),q.compute(d)
        ds.append(d)
        if i>=8:
            for k,m in enumerate([a,b]):rev[k]+=int(dot(m,last[k])<-.5)
            if a[:2]!=b[:2]:acts.append((i,a,b,last))
    c.release()
    for i,a,b,last in acts:
        if i+11>=len(ds):continue
        pts=[projected(ds,i,m,last[k],speed) for k,m in enumerate([a,b])]
        ev.append(dict(t=round(ds[i]['t'],3),points=pts,dirs=[a,b]))
    print(n,trigger,len(acts),rev,[(e['t'],e['points'][0][-1],e['points'][1][-1]) for e in ev],flush=True)
    return dict(run=n,t=trigger,frames=len(ds),changed=len(acts),rev=rev,events=ev)
if __name__=='__main__':
    # One previously recorded hit per run. No tuning on these clips.
    cases=[(1,705.374),(2,756.881),(3,669.574),(4,771.935),(6,793.466),
       (10,911.854),(13,849.559),(19,683.628),(22,641.396),(27,723.646),
       (28,701.921),(29,693.497),(30,698.445),(32,736.71),(33,717.456),
       (42,850.656),(43,903.74),(44,877.642)]
    if len(sys.argv)>1:
        js,v=read(51)
        cases.extend((51,e['t']) for e in js if e.get('wave')==11 and e['event']=='hp_drop')
    rows=[sample(*case) for case in cases]
    print('total',sum(r['frames'] for r in rows),sum(r['changed'] for r in rows),np.sum([r['rev'] for r in rows],axis=0),summary(rows))
    (root/'extra_contacts.json').write_text(json.dumps(rows,ensure_ascii=False),'utf8')

