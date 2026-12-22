from pathlib import Path
r=Path('cv_bot/carbon_shop.py')
s=r.read_text('utf8')
a=s.index('    def _piggy_bank_policy')
b=s.index('    def decide_shop_click',a)
s=s[:a]+'''    def _piggy_bank_policy(self, wave, stats, weapons_owned, gold):
        """Freeze the savings target on first observation each shop.
        The OCR object survives wave reloads. Only carry actual departure gold.
        """
        if not self.has_piggy_bank:
            return 0, False
        bank = self.ocr._savings if hasattr(self.ocr,"_savings") else {}
        self.ocr._savings = bank
        if gold is not None and bank.get("wave") != wave:
            carry = bank.get("left",0) if bank.get("wave")==wave-1 else 0
            # Reinvest previous principal + estimated interest, and save part
            # of fresh income. Release principal over the last shops.
            target = max(carry + carry//5, (gold*55)//100, 55)
            cap = {16:420,17:275,18:140,19:0}.get(wave,520)
            bank.update(wave=wave, opening=gold, target=min(gold,target,cap))
        reserve = bank.get("target",0) if wave < 19 else 0
        critical = wave >= 5 and (stats.get("护甲",0)<wave//3 or
                    stats.get("最大生命值",0)<18+2*wave or
                    max(stats.get("生命窃取",0),stats.get("生命再生",0))<=0)
        return reserve, critical

'''+s[b:]
s=s.replace('setattr(self.ocr, "_persist_locked", {})','setattr(self.ocr, "_persist_locked", {})\n            self.ocr._savings = {}')
s=s.replace('self._piggy_bank_policy(wave, stats, weapons_owned)','self._piggy_bank_policy(wave, stats, weapons_owned, gold)')
a=s.index('                        # PIGGY BANK LOCK-FOR-INTEREST')
b=s.index('                    if sc >= min_buy:',a)
s=s[:a]+'''                    # Check budget BEFORE pre-merging or ranking purchases.
                    if self.has_piggy_bank and wave < 19 and weapons_owned >= 6:
                        floor = piggy_reserve
                        life = (piggy_emergency and sc >= 70 and any(
                            k in t for k in ("护甲","最大生命值","生命窃取","生命再生","缓步动物")))
                        if life or card_sling_t >= 3:
                            floor //= 2
                        if gold is None or price_val is None or gold-price_val < floor:
                            if (sc >= max(65,min_buy) and not card_locked[i] and locked_count < 2
                                    and not skip_labels.get(col_lock_key,0)):
                                lock_candidates.append((sc,lbtn[0],lbtn[1],f"保本:{t[:11]}",col_lock_key))
                            continue
'''+s[b:]
a=s.index('                elif piggy_reserve > 0 and not piggy_emergency:',s.index('            enough_budget = True'))
b=s.index('                else:\n                    min_left',a)
s=s[:a]+'''                elif self.has_piggy_bank and weapons_owned >= 6:
                    min_left = piggy_reserve
                    if wave <= 16 and gold - reroll_cost < min_left + 30:
                        enough_budget = False
'''+s[b:]
s=s.replace('            enough_budget = True','            enough_budget = not (self.has_piggy_bank and (gold is None or reroll_cost >= 900))')
s=s.replace('        # 4. Enter next wave!', '''        # 4. Enter next wave!
        if self.has_piggy_bank and gold is not None:
            self.ocr._savings["left"] = gold
            print(f"[bank] W{wave} opening={self.ocr._savings.get('opening')} target={piggy_reserve} left={gold} expected_interest={gold//5 if wave<19 else 0}")''')
s=s.replace('                if rcost_u <= (28 + wave * 3)', '''                savings = getattr(self.ocr,"_savings",{})
                keep = savings.get("left",0) if self.has_piggy_bank and wave<19 else 0
                if keep and (upg_gold is None or upg_gold-rcost_u < keep+keep//5):
                    return (*(col_btns[best_col] or (132+best_col*242,495)), f"保本升级#{best_col+1} {col_texts[best_col][:18]}")
                if rcost_u <= (28 + wave * 3)''')
r.write_text(s,'utf8')
