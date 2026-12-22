from takeover_backup.night32.trial import CarbonShopBrain
p=CarbonShopBrain.__new__(CarbonShopBrain)
p.has_handcuffs=False
p.has_piggy_bank=False
s={'最大生命值':29,'护甲':3,'攻击速度':35,'速度':12,'远程伤害':8,'生命窃取':4}
p.parse_right_panel_stats=lambda *args,**kwargs:s
def choice(other,amt=3,w=10):
 items=[(130,340,f'心脏 +{amt}最大生命值',1.),(372,340,other,1.),(130,490,'选择',1.),(372,490,'选择',1.),(480,580,'刷新-11',1.)]
 p._upg_reroll_cnt=0
 r=p.pick_best_upgrade(items,w)
 print(other,r)
 return r[0]
assert choice('胸 +1护甲')==372
assert choice('胸 +2护甲',6)==372
assert choice('肩膀 +3远程伤害')==372
assert choice('鼻子 +5幸运')==130
s['最大生命值']=58
assert choice('胸 +1护甲')==372
s['最大生命值']=29
p.has_handcuffs=True
assert choice('胸 +1护甲',9)==372
