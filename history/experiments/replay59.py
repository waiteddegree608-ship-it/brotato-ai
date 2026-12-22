"""Between games only. Same-window test of late-wave route decisions."""
from pathlib import Path
src=Path('testsweep57.py').read_text('utf-8-sig').split('if __name__')[0]
src=src.replace('night57.carbon_planner','night59.carbon_planner').replace('night57.trial','night59.trial').replace('backup/night57','backup/night59')
exec(compile(src,'replay59','exec'))
run('volleys',[(58,15,35.9,134),(58,15,17,76),(1,15,36,134),(1,15,48,100),(58,11,34,80)])
