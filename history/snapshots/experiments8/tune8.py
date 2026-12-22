from pathlib import Path
r=Path('cv_bot/carbon_planner.py')
s=Path('takeover_backup/v3/carbon_planner.py').read_text('utf8')
a=s.index('        elif hp_ratio < self._prev_hp_ratio')
b=s.index('        self._prev_hp_ratio = hp_ratio',a)
s=s[:a]+'''        elif hp_ratio < self._prev_hp_ratio - .065:
            # W8: two hits 429ms apart. Reserve time for capture, key delay
            # and clearing the first part of a breach before immunity ends.
            self._iframe_until_t = t_now + .25
'''+s[b:]
s=s.replace('        if hp_ratio >= .50 and ed0 >= 22 and bd0 >= 15 and not chargers_g:', '''        windups = percept.get("brute_windups", ())
        if hp_ratio >= .50 and ed0 >= 22 and bd0 >= 15 and not chargers_g and not windups:''')
a=s.index('            # MATADOR CONTINUOUS-TIME')
s=s[:a]+'''            # Reward perpendicular clearance, not retreat down the dash axis.
            # Only penalize exposure; a solid obstacle still vetoes the turn.
            for wx, wy, ux, uy in windups:
                ahead = (pgx-wx)*ux + (pgy-wy)*uy
                if not 10 < ahead < 96:
                    continue
                side = (pgx-wx)*uy - (pgy-wy)*ux
                projected = (end_fx-wx)*uy - (end_fy-wy)*ux
                clearance = abs(projected)
                if side * projected < 0 and abs(side) > 6:
                    clearance *= .4
                exposure = max(0., 1. - clearance/25.)
                cost = exposure * min(1., (96.-ahead)/35.) * 23500.
                reflex_score -= cost
                if cost > 2000 and tag == "orbit":
                    tag = "sidestep_brute"
'''+s[a:]
r.write_text(s,'utf8')
r=Path('cv_bot/carbon_shop.py')
s=Path('takeover_backup/v3/carbon_shop.py').read_text('utf8')
s=s.replace('        return total\n\n    def find_button', '''        # First recurring healing source has high value when entering the
        # charger waves. Apply once, independent of the size of the roll.
        if wave >= 4 and stats.get("生命再生",0) <= 0 and stats.get("生命窃取",0) <= 0:
            for sign, amount, key in _STAT_MOD_RE.findall(clean_text):
                if sign in ("+", "十") and key in ("生命再生","生命窃取") and float(amount)+stats.get(key,0)>0:
                    total += 52. if key=="生命窃取" else 38.
                    break
        return total

    def find_button''')
s=s.replace('        sc = self.score_stat_modifiers(text, wave, stats)','''        # Avoid committing to a savings strategy with no sustain and low
        # armor. This also prevents two overlapping piggy bank name bonuses.
        if "存钱罐" in text and wave >= 5 and stats.get("护甲",0)<3 and max(stats.get("生命窃取",0),stats.get("生命再生",0))<=0:
            return 2, 0.
        sc = self.score_stat_modifiers(text, wave, stats)''')
s=s.replace('    ("猪猪存钱罐", 30.0), # Stacks cleanly with \'存钱罐\' (+92 total early Waves 1-7)!','')
r.write_text(s,'utf8')
