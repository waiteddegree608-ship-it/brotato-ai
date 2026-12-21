"""Audit completed runs by actual W11 entry stats. Usage: python batch_hp32.py 33 42"""
import json, re, sys, statistics as st
from pathlib import Path
def load_run(n):
    files=sorted(Path('logs').glob(f'window_night{n:02d}*.txt'))
    files=[f for f in files if re.fullmatch(fr'window_night{n:02d}[a-z]?',f.stem)]
    if not files:return
    s=files[-1].read_text('utf8',errors='replace')
    name=re.findall(r'carbon_run_\d+_\d+\.jsonl',s)
    if not name:return
    js=[json.loads(r) for r in (Path('logs')/name[-1]).read_text('utf8').splitlines() if r.strip()]
    if not js or js[-1].get('outcome') not in ('defeat','victory','win'):return
    stats=next((j['stats'] for j in js if j.get('wave')==10 and j.get('action')=='go'),{})
    hits=[j['t'] for j in js if j.get('wave')==11 and j['event']=='hp_drop']
    return js[-1]['wave'],stats, sum(0 < b-a < .75 for a,b in zip(hits,hits[1:]))
def batch(first,last):
    waves=[]; rows=[]
    for n in range(first,last+1):
        run=load_run(n)
        if not run:continue
        wave,s,pairs=run
        waves.append(wave)
        if s:
            row=[s.get(k) for k in ('最大生命值','护甲','远程伤害','攻击速度','速度','生命窃取')]
            if None not in row:rows.append(row)
            print(n,wave,row,'连续掉血对数',pairs)
    if waves:
        print(f'{first}-{last} 波次 {waves} 过11波 {sum(w>11 for w in waves)}/{len(waves)} 中位 {st.median(waves)} 最高 {max(waves)}')
    if rows:
        print('第11波前血甲远攻速移速吸血中位数',list(map(st.median,zip(*rows))),'样本',len(rows))
if __name__=='__main__':
    if len(sys.argv)==3:batch(*map(int,sys.argv[1:]))
    else:
        for r in [(1,10),(12,21),(22,31),(32,32),(33,42)]:batch(*r)
