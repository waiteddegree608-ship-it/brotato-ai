import cv2,glob,json
from cv_bot.carbon_shop import CarbonShopBrain
cv2.setNumThreads(2);b=CarbonShopBrain();b.reset_run()
c=cv2.VideoCapture(glob.glob('recordings/*224917*mp4')[0])
for j in map(json.loads,open(glob.glob('logs/*224917.jsonl')[0],encoding='utf8')):
 if j['event']!='shop' or j['wave']!=7 or int(j['t']) not in (484,490,495,499):continue
 b.has_piggy_bank=True;b.last_stats=j['stats'].copy()
 c.set(0,(j['t']+.7)*1000);f=c.read()[1];items=b.scan(f)
 z=b.decide_shop_click(items,2,{},f,7,1)
 print(j['t'],j['desc'],z,b.ocr._savings)
 assert z[3]!='reroll' if j['t']>495 else True
 assert not (j['t']>499 and z[-1]=='pre_merge_t2')
