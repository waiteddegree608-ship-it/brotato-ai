from pathlib import Path
from types import SimpleNamespace
import numpy as np
root=Path('takeover_backup/night56')
s=(root/'carbon_breakout.py').read_text('utf8')
needle='    cost = (np.maximum'
assert s.count(needle)==1
s=s.replace(needle,'''    # An old destination must not buy a collision with a wall. Compare
    # first-leg clearance before applying any bonus for holding the goal.
    if lock and min(wx, wy) < 34. and immune <= lag:
        start_room = min(-lo, hi, -top, bot)
        first_room = wall[:, 3]
        pressed = (first_room < 10.) & (first_room < start_room - 6.)
        # Only switch if an equally safe outward lane exists. Keep narrow
        # tangential escapes available when the pack blocks all other paths.
        clear = safe & ~touch.any(1) & (first_room >= min(18.,start_room + 3.))
        clear &= (en >= min(10.,en[ref])) & (bu >= min(9.,bu[ref]))
        if clear.any() and pressed.any():
            safe &= ~pressed
            if min(gx-px-lo,hi-gx+px,gy-py-top,bot-gy+py) < 12.:
                future += 0.24 * np.minimum(90.,np.hypot(px+xx[:,-1]-gx,py+yy[:,-1]-gy))
                owner._exit_goal = lock = None
    cost = (np.maximum''')
(root/'wall57.py').write_text(s,'utf8')
from takeover_backup.night56 import wall57 as new, carbon_breakout as old
def case(m,edge=24,blocked=False):
 d=dict(t=2., player_grid=(10.+edge,55.),bounds_grid=(10.,22.,319.,199.),_pur_view=(0.,0.,0.),enemy_count=15,brute_windups=[],projs=[],chargers_g=[],elites_g=[])
 for k in ('enemy','bullet','spawn','aoe'):d[k+'_edt']=np.full((200,320),99.,np.float32)
 if blocked:d['enemy_edt'][:,int(10+edge+4):]=0.
 o=SimpleNamespace(_exit_goal=(1.96,2.55,19.,160.))
 a=m.steer(o,d,0,(-.707,.707),86.,(9-edge,280.,-24.,133.),[],True,0.)
 return a['legs'][0] if a else 0
for x in [17,20,22,24,26,28,30,32]:
 print(x,case(old,x),case(new,x),case(old,x,True),case(new,x,True))

