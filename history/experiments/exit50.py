from pathlib import Path
b=Path("takeover_backup/night50")
s=(b/"carbon_planner.py").read_text("utf8")
s=s.replace('        self._last_t = t_now', '        previous_t = self._last_t\n        self._last_t = t_now')
s=s.replace('            # Let a clear heading survive', '''            # An overlapping enemy can disappear under the weapons. Keep the
            # escape chosen after losing sight, while that heading is clear.
            if (blind_contact and self._close_contact[0] < previous_t
                    and ed0 >= 32 and self._wave in (11, 12, 17, 19)
                    and idx != -1 and not (in_iframes or chargers_g or windups or moving_projs_g)
                    and not (crossed_live_hazard or crossed_live_enemy)
                    and dx*self._last_dir[0]+dy*self._last_dir[1] > .99
                    and dx*blind_contact[0]+dy*blind_contact[1] >= 0
                    and min(enemy_edt[mid_y,mid_x],enemy_edt[end_y,end_x]) >= 14
                    and min(bullet_edt[mid_y,mid_x],bullet_edt[end_y,end_x]) >= 12
                    and wall_pin_pen >= 0 and reflex_score > -8500):
                total += 18000.

            # Let a clear heading survive''')
(b/'trial.py').write_text(s,'utf8')
source=Path('wall49.py').read_text('utf8')
source=source[:source.index('B=Path')]+'from takeover_backup.night50.trial import CarbonPlanner as New\n'+source[source.index("def run"):source.index("for clip in")]
source=source.replace("if n==48:print","if n==50:print").replace("if i<12:continue","""if n==50 and False:
        print(round(d['t'],3),direction(a),direction(b),a[2],b[2],np.round(p.pursuers[:1],1),q._close_contact,flush=True)
    if i<12:continue""")
exec(source)
samples=[(50,11,787.25),(50,11,769.10),(50,11,777.0),(50,11,792.05),(50,12,869.56),(49,11,872.36),(42,11,855.68),(43,11,914.17),(44,11,901.92),(27,11,741.24),(10,11,923.69),(1,11,724.38),(28,11,726.557),(48,9,624.816)]
import sys
for clip in samples[int(sys.argv[1]):int(sys.argv[2])]:
    run(*clip)
