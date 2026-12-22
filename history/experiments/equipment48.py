from audit48 import *
from cv_bot.carbon_shop import CarbonShopBrain
import cv2,numpy as np
def inspect():
 out=[];tiles=[]
 for i in range(1,48):
    if i==8:continue
    js,v=read(i)
    c=cv2.VideoCapture(str(v))
    for j in js:
        if j.get('action')!='go' or j['wave'] not in (4,6,9,10):continue
        c.set(0,1000*(j['t']+.25))
        ok,f=c.read()
        if not ok: continue
        eq=CarbonShopBrain._scan_equipped_weapon_tiers(f,6)
        nums=[len(eq[k]) for k in range(1,5)]
        if j['wave']==6:
            a=cv2.resize(f[608:757,751:970],(106,72))
            cv2.putText(a,str(i),(1,16),0,.5,(0,255,255),2)
            tiles.append(a)
        out.append([i,j['wave'],js[-1]['wave'],*nums,sum(k*v for k,v in enumerate(nums,1))])
    c.release()
 while len(tiles)%8:tiles.append(np.zeros_like(tiles[0]))
 cv2.imwrite(str(ROOT/'equipment.png'),np.vstack([np.hstack(tiles[i:i+8]) for i in range(0,len(tiles),8)]))
 (ROOT/'equipment.json').write_text(json.dumps(out),'utf8')
 for w in [4,6,9,10]:
    for a,b in [(1,10),(11,32),(33,47)]:
        rows=[r for r in out if r[1]==w and a<=r[0]<=b]
        print(w,a,b,len(rows),st.median(r[-1] for r in rows))
    print('weakest',sorted([r for r in out if r[1]==w],key=lambda r:r[-1])[:7])
if __name__=='__main__':inspect()
