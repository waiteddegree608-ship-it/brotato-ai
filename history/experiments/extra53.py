from cache53 import *
EXTRA=[]
for n in (13,36,37,39,42,43,44,45,49,47,30,26):
    js,v=read(n)
    end=next((j['t'] for j in js if j['event'] in ('upgrade','shop') and j['wave']==8),None)
    if end is not None:
        EXTRA.append((n,8,round(end-3.6,2)))
if __name__=='__main__':
    for clip in EXTRA:generate(*clip)

