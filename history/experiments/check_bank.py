from types import SimpleNamespace
from cv_bot.carbon_shop import CarbonShopBrain
b=CarbonShopBrain.__new__(CarbonShopBrain)
b.ocr=SimpleNamespace()
b.has_piggy_bank=True
for w,g in [(7,91),(8,200),(9,290),(10,360),(11,410),(12,455),(13,530),(14,635),(15,760),(16,820),(17,800),(18,725),(19,620)]:
 reserve,em=b._piggy_bank_policy(w,{},6,g)
 assert b._piggy_bank_policy(w,{},6,g-30)[0]==reserve
 print(w,g,reserve,reserve//5)
 b.ocr._savings['left']=reserve
assert reserve==0
