from audit48 import ROOT
s=(ROOT/'carbon_shop.py').read_text('utf8')
s=s.replace('''        reserved_upgrade = False''','''        # A full tray of whites still lacks bounce damage. Reserve the next
        # cheap roll plus a white refill, not just the price of the roll.
        thin_tray = (4 <= wave <= 6 and weapons_owned == 6 and eq_tiers_pre
                     and len(eq_tiers_pre[1]) >= 4 and not self.has_piggy_bank)
        self.shop_budget_note = ""
        reserved_upgrade = False''')
s=s.replace('''                    if self.has_piggy_bank and wave < 19 and weapons_owned >= 6:''','''                    if prio_tier == 2 and gold is not None and price_val is not None:
                        # When the price of another roll would crowd out an upgrade,
                        # leave low-value filler. Never suppress a weapon or a heal.
                        budget = 18 + 2 * wave + reroll_cost
                        if (thin_tray and 0 < reroll_cost <= wave+3 and rerolls_done < 3
                                and gold >= budget > gold-price_val and sc < 55
                                and not physically_locked and not any(k in t for k in
                                    ("生命","护甲","远程伤害","攻击速度","缓步动物"))):
                            self.shop_budget_note = f"留补武器预算{budget}，跳过{t[:7]}"
                            continue
                        # Cheap, unconditional regen is a fallback after two searches.
                        # Do not pay for a net loss of life steal (e.g. Plant).
                        if (6 <= wave <= 10 and weapons_owned == 6 and rerolls_done >= 2
                                and not self.has_piggy_bank and price_val <= 55
                                and "蘑菇" in t and "+3生命再生" in t.replace(" ","")
                                and stats.get("生命再生",99) in (-1,0,1)
                                and stats.get("生命窃取",99) <= 2
                                and stats.get("最大生命值",99) < 18 + 2*wave
                                and stats.get("远程伤害",0) >= wave-2):
                            sc = max(sc, 45.)
                    if self.has_piggy_bank and wave < 19 and weapons_owned >= 6:''')
s=s.replace('''                if enough_budget:
                    enough_budget = (gold - reroll_cost) >= min_left''','''                # With two locks in hand, don't pay for two new slots when
                # there would be almost no buying power. Free scans still allowed.
                if (7 <= wave <= 10 and weapons_owned == 6 and sum(card_locked)>=2
                        and reroll_cost > wave and gold-reroll_cost < 45):
                    enough_budget = False
                    self.shop_budget_note = "双锁保留购买力"
                if enough_budget:
                    enough_budget = (gold - reroll_cost) >= min_left''')
s=s.replace('''        #    On Ranger ('游侠', -100% HP Regen modification!), +8 HP Regen gives ZERO healing while cutting starting HP by 50%!''','''        #    Avoid starting at half HP in bursts. Ranger's penalty applies to max HP.''')
(ROOT/'shop.py').write_text(s,'utf8')
