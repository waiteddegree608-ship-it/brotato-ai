from evidence48 import *
ev=json.loads((ROOT/'evidence.json').read_text('utf8'))
final=[e for i,e in enumerate(ev) if i not in (6,11,12,13,14,15,16,17)]
assert len(set(e['run'] for e in final))==len(final)==46
report=[]
scores=json.loads((ROOT/'scores.json').read_text('utf8'))
for e in sorted(final,key=lambda x:x['run']):
 n=e['run'];e['scores']=scores.get(str(n));js,v=read(n);w=e['w']
 def trail(a):
    moves=[]
    for i,r in enumerate(a):
        if i and a[i-1][3:6]==r[3:6]:continue
        moves.append([r[0],DIRS[direction(r[3:5])],labels.get(r[5],r[5]),r[6],int(r[8]),r[12] if len(r)>12 else []])
    return moves
 a=logpts(n,w);e['path']=trail([r for r in a if e['end']-r[0]<=4])
 e['hits']=[[x['wave'],x['t'],int(x['before']),int(x['after']),trail(x['trail'])] for x in js if x['event']=='hp_drop']
 e['purchases']=[j['desc'] for j in js if j.get('wave')==w-1 and j['event'] in ('upgrade','shop')]
 e['stats']=js[-1]['stats'];e.pop('all')
 report.append(e)
assert sum(len(e['hits']) for e in report)==403
page=(ROOT/'template.html').read_text('utf-8-sig').replace('RECORDS',json.dumps(report,ensure_ascii=False).replace('</','<\\/'))
Path('REVIEW_01_47.html').write_text(page,'utf8')
