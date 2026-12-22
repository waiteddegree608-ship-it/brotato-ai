"""Rebuild wave 8 dash clips from completed game recordings only."""
from pathlib import Path
ROOT=Path('takeover_backup/night53')
src=Path('clips48.py').read_text('utf8').split('if __name__')[0].replace('takeover_backup.night47.carbon_planner','takeover_backup.night53.carbon_planner').replace('takeover_backup.night47.carbon_vision','takeover_backup.night53.carbon_vision').replace('if n==44','if False').replace('delay=st.median(x[9] for j in js if j.get(\'wave\')==w for x in j.get(\'trail\',[]) if len(x)>9)',"""lat=next(j for j in js if j['event']=='performance' and j['wave']==w)
    delay=st.median([x[9] for j in js if j.get('wave')==w for x in j.get('trail',[]) if len(x)>9] or [lat.get('capture_done_to_input_p95_ms',65)*.78])""")
exec(src)
ROOT=Path('takeover_backup/night53')
DEV=[(53,8,511.36),(53,8,504.85),(52,8,618.15),(52,8,610.62),(52,8,606.05),(48,8,508.6),(51,8,594.2),(46,8,592.9)]
CHECK=[(53,8,498.4),(53,8,506.95),(50,8,474.2),(50,8,479.35),(48,8,488.1),(40,8,537.95),(34,8,472.8),(38,8,558.4),(46,8,597.0),(51,8,588.7)]
def at(n,end):
    with cache(n,end).open('rb') as f:return pickle.load(f)
if __name__=='__main__':
    for clip in DEV+CHECK:generate(*clip)
