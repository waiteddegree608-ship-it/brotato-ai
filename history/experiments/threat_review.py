import json,glob,math
for run in ('232010','233147','234650'):
 d=list(map(json.loads,open(glob.glob('logs/*'+run+'.jsonl')[0],encoding='utf8')))
 for e in d:
  if e.get('wave')!=d[-1]['wave'] or 'trail' not in e:continue
  t=e['trail'];last=t[-1][0]
  s=[r for r in t if last-r[0]<.5]
  n=0;safer=0;opp=0
  for prev,r in zip(s,s[1:]):
   if prev[3]*r[3]+prev[4]*r[4]<-.35:opp+=1
   if not r[10]:continue
   def margin(a,b):
    best=999
    for x,y,vx,vy in r[10]:
     lag=r[9]/1000
     rx=r[1]-x+(prev[3]*78-vx)*lag;ry=r[2]-y+(prev[4]*78-vy)*lag
     ux,uy=78*a-vx,78*b-vy
     tau=max(0,min(.24,-(rx*ux+ry*uy)/max(1,ux*ux+uy*uy)))
     best=min(best,math.hypot(rx+ux*tau,ry+uy*tau))
    return best
   now=margin(*r[3:5]);alt=max(margin(math.cos(i*math.pi/4),math.sin(i*math.pi/4)) for i in range(8))
   n+=1;safer+=int(now<14 and alt>=14)
  print(run,last,len(s)-1,n,safer,opp)
