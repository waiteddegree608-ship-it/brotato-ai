from cache53 import *
from trace51 import heading
from math import hypot
def peek(name):
 for row in json.loads((ROOT/(name+'.json')).read_text('utf8')):
    if not row['changed']:continue
    _,ds=at(row['n'],row['end'])
    for t,d,pts in row['changed']:
        i=min(range(len(ds)),key=lambda j:abs(ds[j][0]['t']-t))
        past,a,_=ds[i-1];cur,b,_=ds[i]
        x,y=cur['player_grid']
        print(row['n'],t,heading([None]*3+list(a))+d,'dist',round(cur['enemy_edt'][round(y),round(x)]),round(cur['bullet_edt'][round(y),round(x)]),'active',len(cur['chargers_g']),len(cur['brute_windups']),'hp',round(cur['hp_ratio'],2),'old',[(round(u-x),round(v-y),round(vx),round(vy)) for u,v,vx,vy in past['chargers_g']],pts and [p[:2] for p in pts])
if __name__=='__main__':peek('dev')
