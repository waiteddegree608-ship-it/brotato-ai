from pathlib import Path
from pack56 import edit
r=Path("takeover_backup/night59")
s=(r/'carbon_shop.py').read_text('utf8')
s=edit(s,'    def parse_hud_gold_and_weapons(','''    def _after_refresh(self, wave, gold):
        # Only trust a corrected suffix if the immediately preceding refresh
        # and its price independently predict all remaining digits.
        prior = getattr(self, "_refresh_balance", None)
        self._refresh_balance = None
        if prior is None or prior[0] != wave or gold is None:
            return gold
        _, before, fee = prior
        if not 0 < fee <= before or fee >= 900 or gold <= before:
            return gold
        expected = before - fee
        if expected >= 10 and str(gold)[1:] == str(expected):
            print(f"[shop-hud] W{wave} read={gold} corrected={expected} after {before}-{fee}")
            return expected
        return gold

    def parse_hud_gold_and_weapons(''')
s=edit(s,'        self.last_stats = {}','        self._refresh_balance = None\n        self.last_stats = {}')
s=edit(s,'        # Each verified refill','        gold = self._after_refresh(wave, gold)\n        # Each verified refill')
s=edit(s,'            if not reroll_red and enough_budget:\n','            if not reroll_red and enough_budget:\n                if gold is not None:\n                    self._refresh_balance = (wave, gold, reroll_cost)\n')
(r/'shop.py').write_text(s,'utf8')
a=(r/'carbon_routes.py').read_text('utf8')
a=edit(a,'def choose(d, last, speed, limits, pursuers, base, totals):','def choose(d, last, speed, limits, pursuers, base, totals, wave=0):')
a=edit(a,'    # Minimize worst exposure first,', '''    # Under a wave-15 volley, the absence of a slash marker in one
    # observation does not establish that the later legs are clear.
    volley = wave == 15 and len(d["projs"]) >= 12 and min(-lo,hi,-top,bottom)<65.
    if volley:
        # Preserve moving-shot predictions and check stationary area hazards.
        shot = np.maximum(shot, np.maximum(0., (10.-d["aoe_edt"][iy,ix])/6.))
        # A branch that spends its second leg pushing into a wall should
        # not count as an independent escape corridor.
        travel = np.hypot(xx[:,6]-xx[:,2],yy[:,6]-yy[:,2])
        stalled = travel < .115*speed
    # Minimize worst exposure first,''')
a=edit(a,'    viable=(cost.reshape','''    if volley:
        cost += .70*stalled
    viable=(cost.reshape''')
a=edit(a,'    if not d[\'slash_tele_count\']:\n        b[:,4:]+=12.','''    if not d['slash_tele_count']:
        dense = wave == 15 and len(d["projs"]) >= 12 and min(-lo,hi,-top,bottom)<65.
        b[:,4:] += 5. if dense else 12.''')
a=a.replace("    if not d['slash_tele_count']:\n        dense = wave == 15 and len(d[\"projs\"]) >= 12 and min(-lo,hi,-top,bottom)<65.","    volley = wave == 15 and len(d[\"projs\"]) >= 12 and min(-lo,hi,-top,bottom)<65.\n    if not d['slash_tele_count']:").replace('if dense else','if volley else').replace('    volley = wave == 15 and len(d["projs"]) >= 12 and min(-lo,hi,-top,bottom)<65.\n    if volley:', '    if volley:')
(r/'routes.py').write_text(a,'utf8')
p=(r/'carbon_planner.py').read_text('utf8')
p=edit(p,'self.pursuers, base, totals)','self.pursuers, base, totals, wave=self._wave)')
(r/'planner.py').write_text(p,'utf8')
(r/'trial.py').write_text(p.replace('from cv_bot import carbon_routes as routes','from takeover_backup.night59 import routes'),'utf8')
from takeover_backup.night59.shop import CarbonShopBrain
q=CarbonShopBrain.__new__(CarbonShopBrain)
for wave,gold,want in [(14,2119,119),(14,119,119),(14,134,134),(14,2118,2118),(15,2119,2119),(14,None,None)]:
 q._refresh_balance=(14,134,15)
 assert q._after_refresh(wave,gold)==want
 assert q._after_refresh(wave,gold)==gold
print("shop checks passed")
