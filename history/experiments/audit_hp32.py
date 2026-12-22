from takeover_backup.night32.carbon_shop import CarbonShopBrain as Old
from takeover_backup.night32.trial import CarbonShopBrain as New
from pathlib import Path
import re,cv2,json
a,b=Old(),New()
for n,w,t in [(32,7,399.2),(9,6,401.4),(18,6,309.1),(24,10,660.7),(31,10,616.4),(29,10,640.1),(28,10,None),(27,7,None),(32,9,586.8),(32,10,None)]:
 s=Path(f'logs/window_night{n:02d}.txt').read_text('utf8')
 if not t:
  m=re.search(r't=([\d.]+)s screen=upgrades wave='+str(w)+r' .*?\n.*升级卡#',s)
  if not m:continue
  t=float(m[1])
 video=re.search(r'window_carbon[^\n]+mp4',s)[0]
 c=cv2.VideoCapture('recordings/'+video)
 for off in (0,.48,-.4):
  c.set(0,(t+off)*1000);f=c.read()[1]
  cache=Path(f'takeover_backup/night32/ocr_{n}_{t}_{off}.json')
  if not cache.exists():cache.write_text(json.dumps(a.scan(f),default=float),'utf8')
  items=json.loads(cache.read_text('utf8'))
  if sum('选择' in x[2] for x in items)>=2:break
 else:print('missing',n,w);continue
 js=Path("logs")/re.findall(r"carbon_run_\d+_\d+\.jsonl",s)[-1]
 prev=[r["stats"] for r in map(json.loads,js.read_text('utf8').splitlines()) if r.get("t",9999)<t and "stats" in r]
 for p in (a,b):
  p.reset_run();p.last_stats=prev[-1].copy();p._upg_reroll_cnt=0
  ans=p.pick_best_upgrade(items,w,f)
  print(n,w,p.last_stats.get('最大生命值'),p.last_stats.get('护甲'),ans[2],flush=True)
