from pathlib import Path
from pack56 import edit
from audit48 import read
import cv2,json
r=Path('takeover_backup/night72')
s=(r/'carbon_shop.py').read_text('utf8')
s=edit(s,'        if search and self.has_piggy_bank and gold is not None:', '''        immobile = (wave in (10,11) and weapons_owned==6 and
                    0 < stats.get("最大生命值",99) < 38 and stats.get("速度",99) < 6)
        if search and self.has_piggy_bank and gold is not None:
            # A 95g item must still fit after the reroll, but an additional
            # 20% reserve can strand the build without HP or movement.
            if immobile:
                piggy_reserve = min(30,piggy_reserve)
                piggy_emergency = True''')
s=edit(s,'                # Gold-efficiency adjustment', '''                if (immobile and not is_card_sling and prio_tier==2 and gold is not None
                        and price_val is not None and 0 < reroll_cost < 900
                        and gold-price_val < piggy_reserve+reroll_cost+110
                        and stats.get("远程伤害",0)>=12 and stats.get("攻击速度",0)>=35
                        and ("镜片" in t or "旗帜" in t)):
                    sc=0.
                # Gold-efficiency adjustment''')
(r/'bank.py').write_text(s,'utf8')
from takeover_backup.night72.bank import CarbonShopBrain
for n,ts in [(72,[663.2,667.6,680.4,683.7,686.9]),(68,[708.5]),(65,[703.4]),(71,[729.2])]:
 j,v=read(n)
 for t in ts:
  a=CarbonShopBrain();a.has_piggy_bank=n in (68,72)
  a.ocr._savings=dict(wave=10,opening=499 if n==72 else 899,target=520)
  stem=str(r.parent/f'night{n}'/(f'f{n}_{t}' if n in (68,65) else str(t)))
  if n==65:stem=str(r.parent/'night68'/f'f65_{t}')
  f=cv2.imread(stem+'.png');items=json.load(open(stem+'.json'))
  a.last_stats=next(x['stats'] for x in j if x.get('t')==t and x['event']=='shop').copy()
  z=a.decide_shop_click(items,0,{},f,10,0 if t==663.2 else 1)
  print(n,t,z[2],flush=True)
  assert {663.2:'刷新',667.6:'合',680.4:'旗帜',683.7:'镜片',686.9:'刷新',708.5:'壁虎',703.4:'出发',729.2:'皮革'}[t] in z[2]

