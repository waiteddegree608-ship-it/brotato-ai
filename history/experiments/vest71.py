from pathlib import Path
from pack56 import edit
import cv2,json
from audit48 import read
r=Path('takeover_backup/night71')
s=(r/'carbon_shop.py').read_text('utf8')
s=edit(s,'        # Otherwise retain the existing discount', '''        # Before the first elite, do not defer protection to fund a discount.
        if wave==10 and weapons_owned==6:
            if "优惠券" in text and (stats.get("远程伤害",99)<9 or stats.get("护甲",99)<5):
                return 2,0.
            # The generic HP penalty jumps at 42. At 43+ HP the vest
            # buys more effective health even with a full -3 HP charge.
            if ("皮革背心" in text and stats.get("最大生命值",0)>=43
                    and 0<=stats.get("护甲",99)<=7 and stats.get("闪避",99)<50):
                sc=max(sc,108.)
        # Otherwise retain the existing discount''')
(r/'vest.py').write_text(s,'utf8')
from takeover_backup.night71.vest import CarbonShopBrain as New
from cv_bot.carbon_shop import CarbonShopBrain as Old
a,b=Old(),New()
for n,ts in [(71,[714.8,721.5,729.2,732.6]),(68,[708.5]),(65,[]),(58,[]),(64,[])]:
 a,b=Old(),New();j,v=read(n)
 for t in ts or [next(x['t'] for x in j if x.get('action')=='go' and x['wave']==10)]:
  stem=str(r/f'{t}' if n==71 else r.parent/'night68'/f'f{n}_{t}')
  f=cv2.imread(stem+'.png');items=json.load(open(stem+'.json'))
  st=next(x['stats'] for x in j if x.get('t')==t and x['event']=='shop')
  res=[]
  for q in (a,b):
   q.last_stats=st.copy()
   res.append(q.decide_shop_click(items,0,{},f,10,0 if t==714.8 else 2)[2])
  print(n,t,res,flush=True)
  if t==729.2:assert '皮革背心' in res[1]
  elif t==714.8:assert '解锁' in res[1]
  elif t!=732.6:assert res[0]==res[1]



