import json,statistics as st
from audit48 import build
from pathlib import Path
rows=build(55)
hud=json.loads(Path('takeover_backup/night51/opening.json').read_text())
for w in [4,7,9,11]:
 print('波',w)
 for low,hi in [(1,20),(21,47),(48,55)]:
    rs=[r for r in rows if low<=r['run']<=hi and r['wave']==w]
    def med(a):return st.median(a) if a else None
    print(low,len(rs),sum(r['end']>w for r in rs),*[med([r[k] for r in rs if r[k]!=None]) for k in ['速度','远程伤害','攻击速度','最大生命值','护甲','hits']], 'bag',med([v['bag'] for n,vs in hud.items() if low<=int(n)<=hi for v in vs if v['wave']==w and v['bag']!=None]))
 for a,b in [(-100,7),(8,14),(15,100)]:
    rs=[r for r in rows if r['wave']==w and a<=r['速度']<=b]
    print(a,len(rs),sum(r['end']>w for r in rs),med([r['hits'] for r in rs]))
 for r in rows:
    if r['wave']==w and r['end']==16:print('best',r['run'],*[r[k] for k in ['速度','远程伤害','攻击速度','最大生命值','护甲','hits']])

