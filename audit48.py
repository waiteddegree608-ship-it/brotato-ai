"""Rebuild all night cohorts exclusively from logged full outcomes, shop observations and trails."""
import json, re, statistics as st, collections, csv
from pathlib import Path
ROOT=Path('takeover_backup/night47')
def read(i):
    f=sorted(p for p in Path('logs').glob(f'window_night{i:02d}*.txt') if re.fullmatch(fr'window_night{i:02d}[a-z]*[.]txt',p.name))[-1]
    s=f.read_text('utf8')
    logs=re.findall(r'carbon_run_\d+_\d+\.jsonl',s)
    if not logs:return [],None
    events=list(map(json.loads,(Path('logs')/logs[-1]).read_text('utf8').splitlines()))
    return events, Path('recordings')/re.findall(r'window_carbon[^\\\n]+?\.mp4',s)[-1]
def build(n):
 rows=[]
 for i in range(1,n+1):
    js,v=read(i)
    if not js or js[-1].get('outcome') not in ('defeat','victory','win'): continue
    end=js[-1];w=end['wave']
    m=re.search('击杀者[ :：]*([^ 重新]+)',end.get('text',''))
    for wave in range(2,w+1):
        prev=[j for j in js if j.get('wave')==wave-1 and j['event']=='shop']
        s=next((j.get('stats') for j in reversed(prev) if j.get('action')=='go'),{})
        if not s:continue
        ev=[j for j in js if j.get('wave')==wave]
        pf=next((j for j in ev if j['event']=='performance'),{})
        hits=[j for j in ev if j['event']=='hp_drop']
        cmds={x[0]:x for e in ev for x in e.get('trail',[])}
        a=[cmds[k] for k in sorted(cmds)]
        pairs=[(x,y) for x,y in zip(a,a[1:]) if 0<y[0]-x[0]<.15]
        fee=sum(int(mm[1]) for j in prev if j.get("action")=='reroll' and (mm:=re.search(r'刷新[-－](\d+)',j['desc'])))
        rows.append(dict(run=i,wave=wave,end=w,killer=m[1] if wave==w and m else '-',fps=pf.get('fps'),lat=pf.get('capture_done_to_input_p95_ms'),
             track=pf.get('pursuit_frames'),cuts=pf.get('pursuit_cuts'),hits=len(hits),double=sum(b['t']-a['t']<.75 for a,b in zip(hits,hits[1:])),
             loss=round(sum((j['before']-j['after']) for j in hits)),rev=round(100*sum(x[3]*y[3]+x[4]*y[4]<-.5 for x,y in pairs)/len(pairs),1) if pairs else None,
             buy=sum(j.get('action')=='buy' and '合成' not in j['desc'] for j in prev),fee=fee,**{k:s.get(k) for k in ['最大生命值','护甲','远程伤害','攻击速度','伤害','速度','生命窃取','生命再生']}))
 return rows
def summary(rows):
 keys='fps lat hits loss rev buy fee 最大生命值 护甲 远程伤害 攻击速度 伤害 速度 生命窃取 生命再生'.split()
 def stats(rr):
    return [len(rr)]+[round(st.median(ls),1) if (ls:=[r[k] for r in rr if r[k]!=None]) else '-' for k in keys]
 print('n',' '.join(keys))
 for a,b in [(1,10),(11,21),(22,32),(33,42),(43,45),(46,47)]:
    print(a,b,stats([r for r in rows if a<=r['run']<=b and 7<=r['wave']<=10]))
 for w in [7,8,10,11]:
    for passed in (False,True):
        rr=[r for r in rows if r['wave']==w and (r['end']>w)==passed]
        print(w,passed,stats(rr))
 print(collections.Counter(r['killer'] for r in rows if r['wave']==r['end']))
 for r in rows:
    if r['wave']==11:print(r['run'],r['end'],r['killer'],*[r[k] for k in keys],r['track'],r['cuts'])
if __name__=='__main__':
 import sys
 rows=build(int(sys.argv[1]) if len(sys.argv)>1 else 47)
 with (ROOT/'waves.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 summary(rows)
