import json,glob
for j in map(json.loads,open(glob.glob('logs/*230827.jsonl')[0],encoding='utf8')):
 if j['wave']==8 and 'trail' in j:
  print(j['event'],j.get('t'),j.get('before'),j.get('after'))
  for a in j['trail'][-14::2]: print(*a[:7],a[9],a[10:])
