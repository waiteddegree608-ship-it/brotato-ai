import cv2,glob,json
from cv_bot.carbon_shop import CarbonShopBrain
from takeover_backup.review234650.carbon_shop import CarbonShopBrain as Old
cv2.setNumThreads(2);c=cv2.VideoCapture(glob.glob('recordings/*234659*mp4')[0]);c.set(0,417100);f=c.read()[1]
b=CarbonShopBrain();old=Old.__new__(Old);old.ocr=b.ocr
items=b.scan(f)
for bot in [old,b]:
 bot.reset_run();bot.last_stats=json.loads(open(glob.glob('logs/*234650.jsonl')[0],encoding='utf8').readlines()[-1])['stats']
 print(bot is old,bot.decide_shop_click(items,1,{},f,7,4))
 if bot is b:
  print('cap',b.decide_shop_click(items,1,{},f,7,5))
  b.has_piggy_bank=True
  print('bank',b.decide_shop_click(items,1,{},f,7,4))
