"""Build the reviewed files in the isolated directory, without changing a running bot."""
from make51 import root,edit
s=(root/'with_collection.py').read_text('utf8')
s=s.replace('from cv_bot import carbon_collect','from cv_bot import carbon_collect, carbon_breakout')
s=s.replace('        self._close_contact = None','        self._close_contact = None\n        self._exit_goal = None\n        self.breakout_decision = None')
s=edit(s,'        self.collect_decision = None','''        self.breakout_decision = None
        if self._wave in (11, 12) and not ring_cage and best_dir != (0., 0.):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            self.breakout_decision = carbon_breakout.steer(
                self, percept, base, self._last_dir, speed_g, limits, self.pursuers,
                can_afford_trade, max(0., self._iframe_until_t - t_now))
            if self.breakout_decision:
                best_dir = _DIRS_8[self.breakout_decision["legs"][0]][:2]
                best_reason = "breakout"
                self.route_decision = None
        else:
            self._exit_goal = None
        self.collect_decision = None''')
s=s[:3]+"""Pure visual movement planning on 320 x 200 distance fields.

The 80 x 50 value field estimates the space available around obstacles.
Local reactions compare nine actions over 0.24 s. A short route search
can rerank them, but either search can still end inside a closing pocket.
On waves 11 and 12 a visible corner can activate a 1.44 s exit search.
Early waves can use a safe detour to collect nearby materials.
"""+s[s.index('"""',3):]
s=s.replace("        self.breakout_decision = None\n        self._collect_clear_since = None","        self.breakout_decision = None\n        self.collect_decision = None\n        self._collect_clear_since = None")
(root/'candidate.py').write_text(s,'utf8')
(root/'combat.py').write_text(s.replace('from cv_bot import carbon_collect, carbon_breakout','from takeover_backup.night51 import carbon_collect, carbon_breakout'),'utf8')
s=(root/'with_stats.py').read_text('utf8')
s=edit(s,'    collect_frames = collect_turns = 0\n    collecting','    breakout_frames = 0\n    collect_frames = collect_turns = 0\n    collecting')
s=edit(s,'                if route:\n                    route_changes','''                breakout = getattr(planner, "breakout_decision", None)
                if breakout:
                    breakout_frames += 1
                    log(dict(event="breakout", wave=wave_est, t=round(now-t_start,3), **breakout))
                if route:
                    route_changes''')
s=edit(s,'                              route])','                              route, breakout])')
s=edit(s,'                         route_changes=route_changes,','                         breakout_frames=breakout_frames, route_changes=route_changes,')
s=edit(s,'                collect_frames = collect_turns = 0','                breakout_frames = 0\n                collect_frames = collect_turns = 0')
s=edit(s,'    breakout_frames = 0\n    collect_frames', '    breakout_frames = 0\n    exit_samples = deque()\n    collect_frames')
s=edit(s,'                while trail and trail[0][0]', '''                # Measure each breakout at entry and after 0.4 and 1.0 seconds.
                # Keep the original episode age through repeated steering changes.
                if breakout and not exit_samples:
                    exit_samples.extend((now, delay) for delay in (0., .4, 1.))
                if exit_samples and now >= sum(exit_samples[0]):
                    onset, sample = exit_samples.popleft()
                    log(dict(event="breakout_sample", wave=wave_est, t=round(now-t_start,3),
                             start=round(onset-t_start,3), sample=sample, frame=trail[-1]))
                while trail and trail[0][0]''')
s=edit(s,'            trail.clear()\n            prev_hp', '            trail.clear()\n            exit_samples.clear()\n            prev_hp')
(root/'candidate_runner.py').write_text(s,'utf8')

