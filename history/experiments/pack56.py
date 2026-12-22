from pathlib import Path
root=Path('takeover_backup/night56')
def edit(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def build(power=True,heal=True,observe=False):
 s=(root/'carbon_planner.py').read_text('utf8')
 s=edit(s,'from cv_bot import carbon_collect, carbon_breakout','from cv_bot import carbon_collect, carbon_breakout\nfrom cv_bot import carbon_heal, carbon_power')
 s=s.replace('        self._last_charge = -10.', '''        self._last_charge = -10.
        self.weapon_tiers = None
        self.pressure = carbon_power.Pressure()
        self.power_veto = False
        self.heal_decision = None
        self._previous_food = None''')
 s=edit(s,'        kill_dir = None','''        kill_dir = None
        rising = self.pressure.update(t_now,percept['enemy_count'])
        rate = carbon_power.single_target(self.weapon_tiers,self._stats)
        self.power_veto = bool(rate and ttk_nearest <= .58 and nm_info is not None
            and float(nm_info[2]) <= 315 and not slash_active and not elites_g
            and (ttk_nearest * _ / max(1.,rate) > .58 or rising)
            and 5. <= math.hypot(nm_info[0]-pgx,nm_info[1]-pgy) <= 44.)'''.replace('ttk_nearest * _','ttk_nearest * old_rate'))
 s=edit(s,'ttk_nearest, _ =','ttk_nearest, old_rate =')
 if power:s=edit(s,'            and ttk_nearest <= 0.58','            and not self.power_veto\n            and ttk_nearest <= 0.58')
 s=edit(s,'        self._last_dir = best_dir','''        self.heal_decision = None
        food = percept.get("healing_targets", percept["fruits"])
        previous = self._previous_food
        self._previous_food = (t_now, food) if food and hp_ratio < .82 else None
        if (previous and self._previous_food and 0 < t_now-previous[0] < .12
                and not (in_iframes or ring_cage or self.pursuers or self.route_decision or self.breakout_decision)
                and not rising and ed0 >= 20 and bd0 >= 18 and best_dir != (0.,0.)
                and best_reason in ("orbit","seek_fruit","pickup_gold","collect_lane")):
            _,cx,cy = percept["_pur_view"]
            targets = [(x*.5,y*.5) for x,y in food if any(
                (x*.5-u*.5-cx)**2+(y*.5-v*.5-cy)**2 < 16 for u,v in previous[1])]
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            self.heal_decision = carbon_heal.choose(percept,self._last_dir,base,speed_g,limits,totals,targets)
            if self.heal_decision:
                best_dir = _DIRS_8[self.heal_decision["direction"]][:2]
                best_reason = "heal_route"
                self.collect_decision = None
        self._last_dir = best_dir''' if heal else '        self._last_dir = best_dir')
 (root/'candidate.py').write_text(s,'utf8')
 (root/'trial.py').write_text(s.replace('from cv_bot import carbon_heal, carbon_power','from takeover_backup.night56 import carbon_heal, carbon_power'),'utf8')
if __name__=='__main__':build()
