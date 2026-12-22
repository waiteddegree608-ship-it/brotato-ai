from pathlib import Path
import cv2,json,re,numpy as np
b=Path('takeover_backup/night38')
s=(b/'carbon_shop.py').read_text('utf8')
i=s.index('        sc = self.score_stat_modifiers(text, wave, stats)')
s=s[:i]+'''        # Six slingshots count as one weapon type. Save the cost of Jelly
        # for stronger cards while another shop remains before the elite.
        if (weapons_owned == 6 and 6 <= wave <= 9 and "果冻" in t_nosp
                and "武器" in t_nosp and "最大生命" in t_nosp):
            return 3, -40.0
'''+s[i:]
(b/'trial.py').write_text(s,'utf8')
from takeover_backup.night38.carbon_shop import CarbonShopBrain as Old
from takeover_backup.night38.trial import CarbonShopBrain as New
a,c=Old(),New()
for n,t,w,buy,rr in [(38,671.5,9,1,1),(36,697.9,9,0,0),(27,412.7,7,1,0),(28,561.4,9,1,0),(38,663.1,9,0,0),(36,712.2,9,2,1)]:
 log=Path(f'logs/window_night{n}.txt').read_text('utf8')
 cap=cv2.VideoCapture('recordings/'+re.search(r'window_carbon[^\n]+mp4',log)[0]);cap.set(0,t*1000);f=cap.read()[1];cap.release()
 cache=b/f'{n}_{t}.json'
 if not cache.exists():cache.write_text(json.dumps(a.scan(f),default=float),'utf8')
 items=json.loads(cache.read_text('utf8'))
 for p in (a,c):
  p.reset_run()
  print(n,t,p.decide_shop_click(items,buy,{},f,w,rr)[2],flush=True)
