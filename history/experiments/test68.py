from pathlib import Path
import cv2, json,shutil
from pack56 import edit
from audit48 import read
r=Path('takeover_backup/night68')
p=Path('cv_bot/carbon_shop.py')
assert p.read_bytes()==(r/p.name).read_bytes()
s=edit((r/'shop68.py').read_text('utf8'),'        if funded:\n            max_rerolls', '''        if search and self.has_piggy_bank and not funded and reroll_cost > 0:
            max_rerolls = 0
        if funded:
            max_rerolls''')
(r/'final68.py').write_text(s,'utf8')
from takeover_backup.night68.final68 import CarbonShopBrain
a=CarbonShopBrain();a.has_piggy_bank=True
a.ocr._savings=dict(wave=10,opening=899,target=520)
a.last_stats=read(68)[0][-1]['stats'].copy()
im=cv2.imread(str(r/'f68_708.5.png'))
items=json.loads((r/'f68_708.5.json').read_text('utf8'))
assert '壁虎' in a.decide_shop_click(items,0,{},im,10,2)[2]
rem=[i for i in items if not (500<i[0]<735 and 120<i[1]<500)]
for g,k,cost,expect in [(481,2,19,'reroll'),(462,3,23,'reroll'),(439,4,27,'reroll'),(412,5,31,'reroll'),(381,6,35,'go'),(235,2,19,'go')]:
 a.parse_hud_gold_and_weapons=lambda *args,**kwargs:(g,6)
 test=[(x,y,'刷新-'+str(cost) if '刷新' in t else t,c) for x,y,t,c in rem]
 action=a.decide_shop_click(test,1,{},im,10,k)
 print(g,k,action[2])
 assert action[3]==expect
assert a._piggy_bank_policy(19,a.last_stats,6,300)[0]==0
shutil.copyfile(r/'final68.py',p)
print('PASS')
