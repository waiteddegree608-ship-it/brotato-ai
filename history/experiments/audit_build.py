import cv2,json,glob
from cv_bot.carbon_shop import CarbonShopBrain
b=CarbonShopBrain();cv2.setNumThreads(2)
c=cv2.VideoCapture(glob.glob('recordings/*223712*mp4')[0])
for j in map(json.loads,open('logs/carbon_run_20261220_223712.jsonl',encoding='utf8')):
 if int(j.get('t',0)) not in (122,124,251,322,329):continue
 c.set(0,(j['t']+.7)*1000);f=c.read()[1]
 items=b.scan(f);b.last_stats=j['stats'].copy()
 if j['event']=='upgrade':z=b.pick_best_upgrade(items,j['wave'],f)
 else:z=b.decide_shop_click(items,0,{},f,j['wave'])
 print(j['t'],j['desc'],z)
