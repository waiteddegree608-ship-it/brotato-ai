"""Create isolated variants; never hot-reload or install into a live game."""
from pathlib import Path
root=Path("takeover_backup/night51")
def edit(s,find,repl):
    assert s.count(find)==1,find
    return s.replace(find,repl)
s=(root/'carbon_planner.py').read_text('utf8')
s=edit(s,'from cv_bot import carbon_routes as routes','from cv_bot import carbon_routes as routes\nfrom cv_bot import carbon_collect')
s=s.replace('        self._close_contact = None', '        self._close_contact = None\n        self._collect_clear_since = None')
s=edit(s,'        self._last_dir = best_dir','''        self.collect_decision = None
        # One clear frame can simply mean the threat flashed white. Require a
        # sustained opening before adding any material detour to the normal plan.
        if (self._wave > 3 or ed0 < 24 or bd0 < 30 or in_iframes
                or slash_active or chargers_g or windups or percept["projs"]):
            self._collect_clear_since = None
        elif self._collect_clear_since is None or self._collect_clear_since > t_now:
            self._collect_clear_since = t_now
        if (self._wave <= 3 and self._collect_clear_since is not None
                and t_now - self._collect_clear_since >= .14
                and not in_iframes and not ring_cage
                and best_reason in ("orbit", "pickup_gold") and not self.route_decision
                and best_dir != (0., 0.)):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            self.collect_decision = carbon_collect.lane(
                percept, self._wave, self._last_dir, speed_g, limits, base, totals)
            if self.collect_decision:
                best_dir = _DIRS_8[self.collect_decision['direction']][:2]
                best_reason = "collect_lane"
        self._last_dir = best_dir''')
(root/'with_collection.py').write_text(s,'utf8')
(root/'trial.py').write_text(s.replace('from cv_bot import carbon_collect','from takeover_backup.night51 import carbon_collect'),'utf8')
r=(root/'runner.py').read_text('utf8')
r=edit(r,'    route_changes = 0\n    prev_hp','    route_changes = 0\n    collect_frames = collect_turns = 0\n    collecting = False\n    prev_hp')
r=edit(r,'                if route:\n                    route_changes', '''                collect = getattr(planner, "collect_decision", None)
                if collect:
                    collect_frames += 1
                    if not collecting:
                        collect_turns += 1
                        log(dict(event="collect_lane", wave=wave_est, t=round(now-t_start,3), **collect))
                collecting = bool(collect)
                if route:
                    route_changes''')
r=edit(r,'                         route_changes=route_changes,','                         route_changes=route_changes, collect_frames=collect_frames, collect_turns=collect_turns,')
r=edit(r,'                route_changes = pursuit_frames = pursuit_cuts = 0','                route_changes = pursuit_frames = pursuit_cuts = 0\n                collect_frames = collect_turns = 0\n                collecting = False')
(root/'with_stats.py').write_text(r,'utf8')

