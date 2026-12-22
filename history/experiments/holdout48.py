from clips48 import *
def holdout():
 for n in range(1,48):
    if n==8:continue
    js,v=read(n);w=js[-1]['wave']
    if any(a==n and b==w for a,b,_ in CLIPS):continue
    a=[e for e in js if e.get('wave')==w and e.get('trail')][-1]
    yield n,w,a['trail'][-1][0]
if __name__=='__main__':
 for clip in holdout():generate(*clip)
