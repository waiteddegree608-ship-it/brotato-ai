from pathlib import Path
from pack56 import edit
from audit48 import read
import json,cv2
r=Path("takeover_backup/night70")
s=(r/'carbon_shop.py').read_text('utf8')
s=edit(s,'        # Crate popup check','''        # The Ranger loses three ranged damage for a nominal -2.
        # With little engineering the Nail cannot offset this on a slingshot.
        card = "".join(x[2] for x in items if 290<x[0]<690 and 220<x[1]<475).replace(" ","")
        if "钉子" in card and "工程" in card and stats.get("工程学",0)<8:
            rec = self.find_button(items, ["回收"], min_y=500, max_y=620)
            if rec and 280<rec[0]<710:
                return rec[0],rec[1],"回收箱子(钉子，工程不足)"
        # Crate popup check''')
s=edit(s,'        sc = self.score_stat_modifiers(text, wave, stats)','''        if "钉子" in t_nosp and "工程" in t_nosp and stats.get("工程学",0)<8:
            return 3, -80.
        # Keep the next offensive purchase affordable when HP is already on target.
        if (weapons_owned==6 and 8<=wave<=10 and stats.get("最大生命值",0)>=42
                and stats.get("护甲",0)>=3 and stats.get("生命窃取",0)>=4
                and stats.get("远程伤害",99)<wave-2 and stats.get("攻击速度",99)<30):
            if "酸液" in t_nosp or ("触手" in t_nosp and stats.get("暴击率",0)<=3):
                return 3,-40.
        sc = self.score_stat_modifiers(text, wave, stats)''')
(r/'trial.py').write_text(s,'utf8')
from takeover_backup.night70.trial import CarbonShopBrain as New
from cv_bot.carbon_shop import CarbonShopBrain as Old
a,b=Old(),New()
for p in sorted(r.glob('box*.json')):
 f=cv2.imread(str(p.with_suffix('.png')));items=json.loads(p.read_text('utf8'))
 x,y=[q.pick_best_upgrade(items,9,f) for q in (a,b)]
 print(p.stem,x[2],y[2])
 if '660.2' in p.stem:assert '回收' in y[2]
 else:assert x==y
j,v=read(70);c=cv2.VideoCapture(str(v))
for t in (573.7,577.3,587.4,783.6):
 e=next(x for x in j if x.get('t')==t and x['event']=='shop')
 c.set(0,(t+.05)*1000);f=c.read()[1];items=a.scan(f)
 result=[]
 for q in (a,b):
  q.last_stats=e['stats'].copy()
  result.append(q.decide_shop_click(items,0,{},f,e['wave'],3 if t==587.4 else 1)[2])
 print(t,result,flush=True)
 if t in (573.7,577.3):assert all(name not in result[-1] for name in ('酸液','触手'))
 else:assert result[0]==result[1]
