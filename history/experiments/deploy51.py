from pathlib import Path
import shutil, json, sys
root = Path('takeover_backup/night51')
dest = Path('cv_bot')
pairs=[('carbon_collect.py','carbon_collect.py'),('carbon_breakout.py','carbon_breakout.py'),('candidate.py','carbon_planner.py'),('candidate_runner.py','runner.py')]
if __name__=='__main__':
    assert list(Path('logs/reviews').glob('*.pending.json'))==[Path('logs/reviews/carbon_run_20261221_132750.pending.json')]
    for a,b in pairs:
        compile((root/a).read_text('utf-8-sig'), b,'exec')
        if a==b:
            assert not (dest/b).exists(), b
        else:
            assert (dest/b).read_bytes()==(root/b).read_bytes(),b
    for a,b in pairs:
        shutil.copyfile(root/a, dest/b)
    print('Deployed', [b for a,b in pairs])
