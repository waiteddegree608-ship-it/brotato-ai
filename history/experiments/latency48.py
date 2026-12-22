from audit48 import *
import numpy as np
def analyze():
    groups=collections.defaultdict(list);records=[]
    for n in [i for i in range(1,48) if i!=8]:
        js,v=read(n)
        for w in range(2,js[-1]['wave']+1):
            ev=[e for e in js if e.get('wave')==w]
            pts={r[0]:r for j in ev for r in j.get('trail',[]) if len(r)>9}
            rows=[pts[k] for k in sorted(pts)]
            if len(rows)<8:continue
            speed=next((j["stats"].get("速度",5) for j in js if j.get('wave')==w-1 and j.get('action')=='go'),5)
            t=np.array([x[0] for x in rows]);lag=np.array([x[9] for x in rows])/1000;cmd=np.array([x[3:5] for x in rows])
            for i,r in enumerate(rows):
                for axis,center in enumerate((160,100)):
                    j=t.searchsorted(r[0]+.075)
                    if j>=len(t) or t[j]-t[i]>.14 or min(abs(x[axis+1]-center) for x in rows[i:j+1])<17:continue
                    vel=(rows[j][axis+1]-r[axis+1])/(t[j]-t[i])
                    if abs(vel)>130 or not i or t[i]-t[i-1]>.12:continue
                    tm=(t[i]+t[j])/2
                    if j<6 or t[j]-t[max(0,j-10)]<.22:continue
                    # Compare commanded directions to motion in non-scrolling axes after command send.
                    u=np.searchsorted(t+lag,tm-np.arange(-.06,.251,.01),side='right')-1
                    if min(u)<0:continue
                    groups[(n,w)].append([vel/(1+.01*speed),*cmd[u,axis]])
            for e in ev:
                if not e.get('trail'):continue
                end=e['trail'][-1][0];a=[x for x in e['trail'] if x[0]>=end-1.25]
                if not a:continue
                revs=[y[0] for x,y in zip(a,a[1:]) if x[3]*y[3]+x[4]*y[4]<-.5]
                reasons=collections.Counter(x[5] for x in a)
                records.append(dict(n=n,w=w,time=end,event=e['event'],before=e.get('before'),after=e.get('after'),ms=round(st.median(x[9] for x in a)),turns=len(revs),last_turn=revs[-1] if revs else '',major=reasons.most_common(1)[0][0],slash=sum(x[8]>0 for x in a),frames=len(a),charge=sum(len(x)>10 and bool(x[10]) for x in a),pursuer=sum(len(x)>12 and bool(x[12]) for x in a) if len(a[0])>12 else None,path=' '.join(f'{x[0]}:{x[3]},{x[4]}:{x[5]}' for k,x in enumerate(a) if k==0 or a[k-1][3:6]!=x[3:6])))
    with (ROOT/'incidents.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    print(len(records),collections.Counter(r['event'] for r in records))
    for lo,hi in [(1,10),(11,21),(22,32),(33,42),(43,47),(1,47)]:
        a=np.array([r for (n,w),ls in groups.items() if lo<=n<=hi for r in ls])
        v=a[:,0];u=a[:,1:]
        corr=np.mean(v[:,None]*u,0)/(np.mean(v*v)*np.mean(u*u,0))**.5
        k=np.argmax(corr)
        print(lo,hi,len(v),'peak ms',k*10-60,'corr',np.round(corr[::3],2),'stable speed',np.percentile(abs(v[(np.abs(u[:,k])==1)&(u[:,k-3]==u[:,k])&(u[:,k+3]==u[:,k])]),[25,50,75]))
if __name__=='__main__':analyze()
