from pathlib import Path
from pack56 import edit
root=Path('takeover_backup/night57')
s=(root/'carbon_planner.py').read_text('utf8')
s=edit(s,'from cv_bot import carbon_collect, carbon_breakout','from cv_bot import carbon_collect, carbon_breakout, carbon_sweep')
s=edit(s,'        pgx, pgy = percept["player_grid"]\n        bounds_g = percept["bounds_grid"]','''        # Slasher eggs do not spawn before wave 7. A stationary blob
        # cannot justify a detour around early materials.
        if self._wave < 7 and percept.get("eggs_g"):
            percept = dict(percept, eggs_g=[])
        pgx, pgy = percept["player_grid"]
        bounds_g = percept["bounds_grid"]''')
s=s.replace('        self._collect_clear_since = None\n','        self._collect_clear_since = None\n        self._material_goal = None\n',2)
s=edit(s,'        if (self._wave <= 10 and self._collect_clear_since is not None','''        # Before wave 11, plan a route through multiple materials. The
        # general planner keeps authority over combat and emergency movement.
        if (1 <= self._wave <= 10 and ed0 >= 17 and bd0 >= 18
                and not (in_iframes or ring_cage or slash_active or windups
                         or self.pursuers or self.route_decision or self.breakout_decision)
                and best_reason in ("orbit","pickup_gold","seek_fruit","egg_lane")
                and best_dir != (0.,0.)):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            self.collect_decision = carbon_sweep.sweep(
                self, percept, self._last_dir, speed_g, limits, base, totals)
            if self.collect_decision:
                best_dir = _DIRS_8[self.collect_decision['direction']][:2]
                best_reason = "collect_lane"
        else:
            self._material_goal = None
        if (not self.collect_decision and self._wave <= 10 and self._collect_clear_since is not None''')
(root/'candidate.py').write_text(s,'utf8')
(root/'trial.py').write_text(s.replace('from cv_bot import carbon_collect, carbon_breakout, carbon_sweep','from cv_bot import carbon_collect, carbon_breakout\nfrom takeover_backup.night57 import carbon_sweep'),'utf8')
s=Path('testmix56.py').read_text('utf8').split('if __name__')[0].replace('night56.carbon_planner','night57.carbon_planner').replace('night56.mixed','night57.trial').replace('backup/night56','backup/night57').replace("d['coins'] if math","d['coins']+d['fruits'] if math")
s+="""if __name__=='__main__':
 run('sweep',[(57,6,t,84) for t in (6,14,23,31,39,45)]+[(57,9,t,72) for t in (10,24,32,41,49,54)]+[(56,4,19,66),(56,5,23,66),(56,6,27,66),(48,6,35,66),(55,5,25,66),(52,6,21,66)])
"""
Path('testsweep57.py').write_text(s,'utf8')
