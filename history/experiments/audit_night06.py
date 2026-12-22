import json,glob,cv2,pathlib
from cv_bot.carbon_shop import CarbonShopBrain
from takeover_backup.night06.carbon_shop import CarbonShopBrain as Old
for video,log,t,w in [('012603','012554',747,10),('012603','012554',751,10),('011241','011232',642,9)]:
 c=cv2.VideoCapture(glob.glob('recordings/*'+video+'.mp4')[0]);c.set(0,t*1000);f=c.read()[1];c.release()
 p=pathlib.Path('takeover_backup/night06/%s.json'%t)
 if not p.exists():p.write_text(json.dumps(CarbonShopBrain().scan(f),default=float))
 items=json.loads(p.read_text())
 stats=[r['stats'] for r in map(json.loads,open(glob.glob('logs/*'+log+'.jsonl')[0],encoding='utf8')) if r.get('event')=='shop' and r['t']<=t][-1]
 acts=[]
 for cls in (Old,CarbonShopBrain):
  b=cls();b.has_piggy_bank=True;b.last_stats=stats.copy()
  b._piggy_bank_policy(w,stats,6,439 if w==10 else 365)
  acts.append(b.decide_shop_click(items,0,{},f,w)[2])
 print(t,acts,flush=True)
 if t==747:
  for sp,pen in [(12,5),(13,8),(13,5)]:
   v=b._evaluate_card('士兵头盔 道具 +3护甲 +5最大生命值 -%d%%速度'%pen,w,dict(stats,速度=sp),6)
   assert (v[1]>0)==(sp==13 and pen==5),v
  assert '士兵头盔' in acts[1]
 else:assert acts[0]==acts[1]
