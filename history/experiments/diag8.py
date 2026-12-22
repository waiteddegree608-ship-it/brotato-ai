import json,glob,math,collections
js=list(map(json.loads,open(glob.glob('logs/*224917.jsonl')[0],encoding='utf8')))
for j in js:
 if j['event']=='hp_drop':
  t=j['trail'];print(j['wave'],j['t'],j['before'],j['after'],t[-1][1:6],t[-1][7],round(max(math.dist(x[1:3],y[1:3]) for x,y in zip(t,t[1:])) if len(t)>1 else 0),sum(x[3:5]!=y[3:5] for x,y in zip(t,t[1:])))
 if j['event']=='performance':print(j)
 if j.get('action')=='go' and j['wave']==7:print(j)
