import cv2,json,glob
from cv_bot.carbon_shop import CarbonShopBrain
cv2.setNumThreads(2);b=CarbonShopBrain();c=cv2.VideoCapture(glob.glob('recordings/*224917*mp4')[0])
for j in map(json.loads,open(glob.glob('logs/*224917.jsonl')[0],encoding='utf8')):
 if int(j.get('t',0)) not in (263,269,354,479):continue
 b.reset_run();b.last_stats=j['stats'].copy()
 c.set(0,(j['t']+.6)*1000);f=c.read()[1];items=b.scan(f)
 z=b.pick_best_upgrade(items,j['wave'],f) if j['event']=='upgrade' else b.decide_shop_click(items,0,{},f,j['wave'])
 print(j['t'],j['desc'],z)
