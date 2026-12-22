from pathlib import Path
import glob,cv2,json,pathlib
from cv_bot.carbon_shop import CarbonShopBrain
from takeover_backup.night09.carbon_shop import CarbonShopBrain as Old
b=CarbonShopBrain();old=Old()
for vid,t,w in [('020756',403,6),('011241',612,9),('020756',399,6),('005246',488,8),('005246',485,8),('005246',685,10),('003907',636,10),('003907',475,8)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+vid+'.mp4')[0]);c.set(0,t*1000);f=c.read()[1];c.release()
 p=pathlib.Path('takeover_backup/night04/%d.json'%t)
 if vid in ("020756","011241"):p=Path("takeover_backup/night09")/p.name
 if not p.exists(): p.write_text(json.dumps(b.scan(f),default=float))
 items=json.loads(p.read_text())
 log='020744' if vid=='020756' else '011232' if vid=='011241' else '005237' if vid=='005246' else '003858'
 j=min((r for r in map(json.loads,open(glob.glob('logs/*'+log+'.jsonl')[0],encoding='utf8')) if r.get('event')=='upgrade' and r['wave']==w and r['t']<=t),key=lambda r:t-r['t'])
 for x in (old,b):x.last_stats=j['stats'].copy()
 print(t,[x.pick_best_upgrade(items,w,f)[2] for x in (old,b)],flush=True)
