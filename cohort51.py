"""Compare effective resources and logged damage for completed runs; missing readings are not zeroes."""
from audit48 import read
import sys, json, statistics
from pathlib import Path
ROOT=Path('takeover_backup/night51')
def stats(end):
    hud=json.loads((ROOT/'opening.json').read_text('utf8'))
    waves={}; cases={}; bag={}
    for run in range(1,end+1):
        if run==8:continue
        es,_=read(run)
        if not es or es[-1].get('outcome') not in ('defeat','win','victory'):continue
        waves[run]=es[-1]['wave']
        for j in es:
            if j.get('event')!='performance':continue
            w=j['wave']
            hits=[h['t'] for h in es if h['event']=='hp_drop' and h['wave']==w]
            turns=[a['t'] for a in es if a.get('wave')==w and a['event']=='collect_lane']
            near=[h for h in hits if any(0<h-t<=.40 for t in turns)]
            cases[run,w]=(len(hits)>0,j.get('collect_frames',0),len(turns),len(near),
                          j['fps'],j.get('capture_done_to_input_p95_ms'))
        for row in hud.get(str(run),[]):
            if row['bag'] is not None:bag[run,row['wave']]=row['bag']
    def med(a):
        vals=[x for x in a if x is not None]
        return round(statistics.median(vals),1) if vals else None
    print('波段 开场积压中位(样本) 有显著掉血局数/有记录局数 绕行帧/段 其后0.4秒掉血数 FPS中位 P95中位')
    for lo,hi in [(1,51),(48,51),(52,end)]:
        group=[n for n in waves if lo<=n<=hi]
        if not group:continue
        results=[waves[n] for n in group]
        print(lo,hi,'过11',sum(w>11 for w in results),'/',len(results),'中位',med(results),'最高',max(results))
        for w in (1,2,3,4,5,6,7,8,9,10,11,12):
            a=[cases[n,w] for n in group if (n,w) in cases]
            if not a:continue
            b=[bag[n,w] for n in group if (n,w) in bag]
            print(w,med(b),len(b),sum(z[0] for z in a),'/',len(a),
                  sum(z[1] for z in a),sum(z[2] for z in a),sum(z[3] for z in a),med(z[4] for z in a),med(z[5] for z in a))
if __name__=='__main__':stats(int(sys.argv[1]))

