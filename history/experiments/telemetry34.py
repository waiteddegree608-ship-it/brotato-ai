from pathlib import Path
b=Path('takeover_backup/night34')
s=(b/'runner.py').read_text('utf8').replace('    combat_ticks = 0\n    combat_time_acc', '    combat_ticks = 0\n    pursuit_frames = pursuit_cuts = 0\n    combat_time_acc',1)
s=s.replace('                keys.apply_vector(dx, dy, threshold=0.25)','''                keys.apply_vector(dx, dy, threshold=0.25)
                threats = getattr(planner, "pursuers", ())
                if threats:
                    pursuit_frames += 1
                if reason == "evade_pursuer":
                    pursuit_cuts += 1
                    log(dict(event="pursuit_cut", wave=wave_est, t=round(now-t_start,3),
                             direction=[round(dx,2),round(dy,2)],
                             relative_xy_speed=[[round(v,1) for v in row] for row in threats]))''')
s=s.replace('fps=round(combat_ticks/combat_time_acc, 2),','''fps=round(combat_ticks/combat_time_acc, 2),
                         pursuit_frames=pursuit_frames, pursuit_cuts=pursuit_cuts,''').replace('                delays.clear()', '                pursuit_frames = pursuit_cuts = 0\n                delays.clear()')
assert s.count('pursuit_frames = pursuit_cuts = 0')==2
(b/'new_runner.py').write_text(s,'utf8')
