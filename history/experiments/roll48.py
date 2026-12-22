from audit48 import *
def opportunities():
 for n in range(1,48):
    if n==8:continue
    js,v=read(n)
    for w in range(5,min(js[-1]['wave'],13)):
        shop=[e for e in js if e.get('wave')==w and e['event']=='shop']
        for i,e in enumerate(shop):
            if e['action']!='reroll':continue
            m=re.search(r'刷新[-－](\d+).*?剩(\d+)金.*?武6/6',e['desc'])
            if not m:continue
            fee,gold=map(int,m.groups())
            tail=shop[i+1:]
            page=tail[:next((k for k,u in enumerate(tail) if u['action']=='reroll'),len(tail))]
            yield n,w,i,fee,gold-fee,any(x['action']=='buy' for x in page),any(x['action']=='lock' and '锁定' in x['desc'] for x in page),tail
if __name__=='__main__':
 rows=list(opportunities())
 for low,hi in [(0,35),(35,45),(45,55),(55,65),(65,80),(80,100),(100,5000)]:
    s=[r for r in rows if low<=r[4]<hi]
    print(low,hi,len(s),sum(r[5] for r in s),sum(r[6] for r in s),sum(r[3] for r in s))
 for base in [25,30,35,40,45]:
    visited=set();cost=buys=locks=0;miss=[]
    for n,w,i,fee,left,b,l,tail in rows:
        if (n,w) in visited or left>=base+2*w or fee<=w or w>10:continue
        visited.add((n,w))
        buys+=any(x['action']=='buy' for x in tail)
        locks+=any(x['action']=='lock' and '锁定' in x['desc'] for x in tail)
        cost+=fee
        miss.extend(x['desc'][:20] for x in tail if x['action']=='buy')
    print(base,len(visited),cost,buys,locks,miss[:8])
