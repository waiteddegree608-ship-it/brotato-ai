from pathlib import Path
b=Path("takeover_backup/night50")
s=(b/"carbon_planner.py").read_text("utf8")
s=s.replace('        self._close_contact = None','        self._close_contact = None\n        self._last_close_pursuer = None')
s=s.replace('        self.pursuers = _pursuers(self, percept, t_now)', '''        self.pursuers = _pursuers(self, percept, t_now)
        # The player mask can hide a bandaged pursuer at contact. Retain
        # only its bearing for a few frames, never a synthetic detection.
        if self._wave in (11, 12, 17, 19):
            near = min(self.pursuers, key=lambda m: math.hypot(m[0], m[1]), default=None)
            if near:
                r = math.hypot(near[0], near[1])
                if 8 <= r <= 20:
                    self._last_close_pursuer = (t_now, -near[0] / r, -near[1] / r)
            if (self._last_close_pursuer and ed0 >= 16 and bd0 >= 18
                    and not (slash_active or in_iframes or moving_projs_g or windups or chargers_g)):
                stamp, ax, ay = self._last_close_pursuer
                age = t_now - stamp
                if 0 < age < .16:
                    blind_contact = (ax, ay, 1. - age / .16)''')
(b/'trial.py').write_text(s,'utf8')
source=Path('wall49.py').read_text('utf8')
source=source[:source.index('B=Path')]+'from takeover_backup.night50.trial import CarbonPlanner as New\n'+source[source.index("def run"):source.index("for clip in")]
source=source.replace("if n==48:print","if n==50:print").replace("if i<12:continue","""if n==50 and 785.8<d['t']<786.6:
        print(round(d['t'],3),direction(a),direction(b),a[2],b[2],np.round(p.pursuers[:1],1),q._last_close_pursuer,flush=True)
    if i<12:continue""")
exec(source)
samples=[(50,11,787.25),(50,11,769.10),(50,11,777.0),(50,11,792.05),(50,12,869.56),(49,11,872.36),(42,11,855.68),(43,11,914.17),(44,11,901.92),(27,11,741.24),(10,11,923.69),(1,11,724.38),(28,11,726.557),(48,9,624.816)]
import sys
for clip in samples[int(sys.argv[1]):int(sys.argv[2])]:
    run(*clip)
