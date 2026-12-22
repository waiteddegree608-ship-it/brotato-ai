"""Prepare planner and telemetry for offline verification before installing."""
from pathlib import Path
root=Path('takeover_backup/night53')
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
s=(root/'testplanner.py').read_text('utf8')
s=s.replace("        self._dash_history = ()\n        self._wave", "        self._dash_history = ()\n        self.coasted_dashes = ()\n        self._wave")
s=s.replace("        self._dash_history = ()\n        self._orbit_sign", "        self._dash_history = ()\n        self.coasted_dashes = ()\n        self._orbit_sign")
s=replace(s,"        if self._wave == 8 and '_pur_view' in percept:", """        # Keep a fast incoming charge for one missing observation in W8.
        # Account for camera motion. Expire it immediately if already in
        # contact, hit, or two other charges occupy the detector's slots.
        self.coasted_dashes = ()
        if self._wave == 8 and '_pur_view' in percept:""")
s=replace(s,"            # Only original measurements may seed the following frame.","            # Do not feed planner extrapolations back to the next frame.")
s=replace(s,"                percept = dict(percept, chargers_g=list(measured) + missing)","""                self.coasted_dashes = tuple(missing)
                percept = dict(percept, chargers_g=list(measured) + missing)""")
(root/'candidate.py').write_text(s,'utf8')
s=(root/'runner.py').read_text('utf8')
s=replace(s,"    breakout_frames = 0\n    exit_samples","    coast_frames = 0\n    breakout_frames = 0\n    exit_samples")
s=replace(s,"                breakout = getattr(planner", """                coast = getattr(planner, "coasted_dashes", ())
                if coast:
                    coast_frames += 1
                    log(dict(event="dash_coast", wave=wave_est, t=round(now-t_start,3),
                             player=[round(float(a),1) for a in percept["player_grid"]],
                             predicted=[[round(float(a),1) for a in row] for row in coast],
                             move=[round(dx,2),round(dy,2)], reason=reason))
                breakout = getattr(planner""")
s=replace(s,"                         breakout_frames=breakout_frames,", "                         coast_frames=coast_frames,\n                         breakout_frames=breakout_frames,")
s=replace(s,"                breakout_frames = 0\n                collect_frames","                coast_frames = 0\n                breakout_frames = 0\n                collect_frames")
(root/'candidate_runner.py').write_text(s,'utf8')
