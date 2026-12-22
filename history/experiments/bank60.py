from pathlib import Path
from pack56 import edit
import shutil,cv2
from audit48 import read
root=Path('takeover_backup/night60')
src=Path('cv_bot/carbon_shop.py')
bak=root/src.name
if not bak.exists():shutil.copyfile(src,bak)
assert src.read_bytes()==bak.read_bytes()
s=bak.read_text('utf8')
s=edit(s,'        return reserve, critical','''        # The first Pursuer wave needs room to kite and recover between hits.
        # Keep rerolls above principal. Allow defensive purchases only under
        # the existing half-reserve rule when both stats are weak.
        critical = critical or (wave == 10 and stats.get("速度", 99) < 10
            and max(stats.get("生命窃取", 99), stats.get("生命再生", 99)) < 5)
        return reserve, critical''')
s=edit(s,'                        if life or card_sling_t >= 3:', '''                        mobility = (wave == 10 and piggy_emergency and sc >= 70
                            and stats.get("速度", 99) < 10 and any(
                                sign in ("+", "十") and key == "速度"
                                for sign, _, key in _STAT_MOD_RE.findall(t)))
                        if life or mobility or card_sling_t >= 3:''')
(root/'trial.py').write_text(s,'utf8')
from takeover_backup.night60.carbon_shop import CarbonShopBrain as Old
from takeover_backup.night60.trial import CarbonShopBrain as New
a=Old();b=New()
for run in (60,58,59,57):
 j,v=read(run);go=next((x for x in j if x.get('action')=='go' and x['wave']==10),None)
 if not go:continue
 c=cv2.VideoCapture(str(v));c.set(0,(go['t']+.05)*1000);ok,f=c.read();c.release()
 items=a.scan(f)
 for p in (a,b):
    p.reset_run();p.has_piggy_bank=run==60
    if run==60:p.ocr._savings=dict(wave=10,opening=686,target=377)
    print(run,p.decide_shop_click(items,3,{},f,10,1)[2],flush=True)
b.reset_run();b.has_piggy_bank=True
for w,v,l,expect in [(9,6,2,False),(10,6,2,True),(10,10,2,False),(10,6,5,False),(11,6,2,False)]:
 d={'最大生命值':45,'护甲':5,'速度':v,'生命窃取':l,'生命再生':2}
 assert b._piggy_bank_policy(w,d,6,686)[1]==expect
print('PASS')
