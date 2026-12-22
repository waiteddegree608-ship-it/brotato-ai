from audit48 import *
from takeover_backup.night47.carbon_shop import CarbonShopBrain as Old
import cv2,sys
cases=[(47,379.2),(47,213.1),(47,229.5),(47,369.7),(47,390.2),(45,748.6),(44,509.3),(19,648.7),(22,385.1),(26,477.9),(29,502.6),(41,368.2),(45,418.7),(44,319.2),(46,442.4),(18,318.6)]
def replay():
 a=Old()
 if 'scan' not in sys.argv:
    from takeover_backup.night47.shop import CarbonShopBrain as New
    b=New()
 for n,t in cases:
    js,v=read(n);j=next(x for x in js if x.get('t')==t and x['event']=='shop')
    w=j['wave'];prev=[e for e in js if e['event']=='shop' and e['wave']==w and e['t']<t]
    buy=sum(x['action']=='buy' for x in prev);roll=sum(x['action']=='reroll' for x in prev)
    c=cv2.VideoCapture(str(v));c.set(0,t*1000);f=c.read()[1];c.release()
    fp=ROOT/f'ocr_{n}_{t}.json'
    if not fp.exists():fp.write_text(json.dumps(a.scan(f),default=float),'utf8')
    items=json.loads(fp.read_text('utf8'))
    if 'scan' in sys.argv:
        print(n,t,len(items),flush=True);continue
    ans=[]
    for p in (a,b):
        p.reset_run();p.ocr._persist_locked={};p.last_stats=j['stats'].copy()
        ans.append(p.decide_shop_click(items,buy,{},f,w,roll))
    print(n,w,t,ans[0][2],'=' if ans[0]==ans[1] else ans[1][2],flush=True)
    if n in (41,45,44,46,18) and j['action']=='buy':assert ans[0]==ans[1],ans
if __name__=='__main__':replay()
