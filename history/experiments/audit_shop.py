import cv2,glob,json,os
from cv_bot.carbon_shop import CarbonShopBrain
cv2.setNumThreads(2)
c=cv2.VideoCapture(glob.glob('recordings/*222025*')[0])
b=CarbonShopBrain()
for t in (678,674,495,499,682):
 c.set(0,t*1000);f=c.read()[1];fn='takeover_backup/ocr%d.json'%t
 if not os.path.exists(fn):json.dump(b.scan(f),open(fn,'w'),default=float)
 items=json.load(open(fn))
 b.reset_run()
 a=b.decide_shop_click(items,0,{},f,8 if t<600 else 10)
 assert a[-1]=='pre_merge_t2',a
 items=[row for row in items if not ('/' in row[2] and row[1]>540)]
 items.append([789,580,'\u6b66\u5668(5/6)',1.])
 z=b.decide_shop_click(items,1,{a[-1]:1},f,8 if t<600 else 10)
 print(t,a[2],z[:4])
 assert z[3]=='buy' and abs(z[0]-(375 if t in (678,682) else 615))<55,z
