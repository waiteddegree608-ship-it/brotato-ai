from pathlib import Path
from pack56 import edit
import shutil
r=Path('takeover_backup/night65')
src=Path('cv_bot/carbon_planner.py')
bak=r/src.name
if not bak.exists():shutil.copyfile(src,bak)
assert src.read_bytes()==bak.read_bytes()
routes=Path('cv_bot/carbon_routes.py')
rb=r/routes.name
if not rb.exists():shutil.copyfile(routes,rb)
assert rb.read_bytes()==routes.read_bytes()
s=edit(rb.read_text('utf8'),'    viable=(cost.reshape', '''    # When approaching a dense pack, count independent exits 0.6 to 1.0s
    # away. Paths clipped against the same edge cannot represent distinct exits.
    if d['enemy_count']>=14 and not d['slash_tele_count']:
        ex = xx[:,-1] + .40 * speed * (_X[:,-1]-_X[:,-2])/.05
        ey = yy[:,-1] + .40 * speed * (_Y[:,-1]-_Y[:,-2])/.05
        tx=np.clip(np.rint(ex+px).astype(np.int32),0,319)
        ty=np.clip(np.rint(ey+py).astype(np.int32),0,199)
        free=(ex>=lo)&(ex<=hi)&(ey>=top)&(ey<=bottom)&(enemy[ty,tx]>=15)&(e[:,-3:].min(1)>=11)
        exits=((cost<.60)&free).reshape(8,5,3).any(2).sum(1)
        if exits.max()>=2:
            cost+=np.repeat(np.maximum(0.,2-exits)*.16,15)
    viable=(cost.reshape''')
(r/'room.py').write_text(s,'utf8')
s=edit(bak.read_text('utf8'),'from cv_bot import carbon_routes as routes','from cv_bot import carbon_routes as routes\nfrom takeover_backup.night65 import room')
s=edit(s,'k, self.route_decision = routes.choose','k, self.route_decision = (room if self._wave in (11,12) else routes).choose')
(r/'trial_room.py').write_text(s,'utf8')

a=Path('testsweep57.py').read_text('utf-8-sig').split('if __name__')[0].replace('night57','night65').replace('q.collect_decision','q.route_decision')
a=a.replace('night65.trial import','night65.trial_room import')
exec(compile(a,'dash65','exec'))
run('space',[(64,11,32,196),(63,11,36,155),(65,11,41,145),(58,11,41,105),(61,11,28,128),(56,11,51,144)])
