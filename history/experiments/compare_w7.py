import json,glob,numpy as np
rows=[]
for fn in glob.glob('logs/carbon_run*jsonl'):
 try:
  js=[json.loads(l) for l in open(fn,encoding='utf8')]
  if js[-1]['event']!='end' or js[-1]['outcome']!='defeat':continue
  j=next(j for j in js if j.get('action')=='go' and j['wave']==6)
  rows.append([js[-1]['wave']]+[j['stats'][k] for k in '最大生命值 护甲 速度 远程伤害 攻击速度 伤害 生命再生 生命窃取 收获'.split()])
 except:pass
a=np.array(rows)
for g in (a[a[:,0]<=8],a[(a[:,0]>8)&(a[:,0]<11)],a[a[:,0]>=11]):
 print(len(g),np.round(g.mean(0),1))
