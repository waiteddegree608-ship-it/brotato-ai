from pathlib import Path
import shutil
from pack56 import edit
r=Path('takeover_backup/night61')
for n in ['carbon_sweep.py','carbon_planner.py']:
 if not (r/n).exists():shutil.copyfile(Path('cv_bot')/n,r/n)
s=(r/'carbon_sweep.py').read_text('utf8')
s=edit(s,'            if count[j] >= 5:\n                focus = far[j]', '''            if count[j] >= 5:
                # Pick an exposed pickup on the rim, not the deepest point
                # of a guarded pile. Keep existing first-leg safety checks.
                if owner._wave == 9:
                    fx = np.clip(np.rint(far[:,0]+ox).astype(int),0,319)
                    fy = np.clip(np.rint(far[:,1]+oy).astype(int),0,199)
                    room = np.minimum(d["enemy_edt"][fy,fx],d["bullet_edt"][fy,fx])
                    room = np.minimum(room,d["spawn_edt"][fy,fx])
                    rim = (count >= 3) & (room >= 14)
                    if rim.any():
                        rank = np.linalg.norm(far,axis=1)-np.minimum(room,25)*.7-np.minimum(count,7)*2.
                        j = int(np.argmin(np.where(rim,rank,np.inf)))
                focus = far[j]''')
# A target can be held while this branch is considered but not selected.
s=s.replace('            j = int(np.argmax(count','            edge_idx = int(np.argmax(count').replace('if count[j] >= 5:', 'if count[edge_idx] >= 5:').replace('j = int(np.argmin(np.where(rim','edge_idx = int(np.argmin(np.where(rim').replace('focus = far[j]','focus = far[edge_idx]').replace('cluster=int(count[j])','cluster=int(count[edge_idx])')
(r/'edge.py').write_text(s,'utf8')
p=(r/'carbon_planner.py').read_text('utf8').replace('from cv_bot import carbon_collect, carbon_breakout, carbon_sweep','from cv_bot import carbon_collect, carbon_breakout\nfrom takeover_backup.night61 import edge as carbon_sweep')
(r/'trial.py').write_text(p,'utf8')
src=Path('testsweep57.py').read_text('utf-8-sig').split('if __name__')[0].replace('night57.carbon_planner','night61.carbon_planner').replace('night57.trial','night61.trial').replace('backup/night57','backup/night61')
exec(compile(src,'edge61','exec'))
run('edge',[(61,9,k,62) for k in (32,40,47,55)]+[(57,9,32,60),(58,9,35,60),(59,9,15,60),(60,9,22,60)])
