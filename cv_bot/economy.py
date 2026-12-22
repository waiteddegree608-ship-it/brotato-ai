"""Budget rules with explicit per-run state. No OCR or window imports."""
from typing import NamedTuple


class Budget(NamedTuple):
    reserve: int
    emergency: bool
    gaps: list[str]
    urgent: bool
    search: bool
    immobile: bool


def savings_target(bank, wave, stats, gold):
    """Remember the opening balance. The caller sets bank["left"] at departure."""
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
    # The first Pursuer wave needs room to kite and recover between hits.
    # Keep rerolls above principal. Allow defensive purchases only under
    # the existing half-reserve rule when both stats are weak.
    critical = critical or (wave == 10 and stats.get("速度", 99) < 10
        and max(stats.get("生命窃取", 99), stats.get("生命再生", 99)) < 5)
    return reserve, critical

def ranger_budget(bank, has_bank, wave, stats, weapons_owned, gold):
    piggy_reserve, piggy_emergency = (
        savings_target(bank, wave, stats, gold) if has_bank else (0, False)
    )
    weak = []
    if 7 <= wave <= 18 and weapons_owned >= 6:
        for key, goal in (("远程伤害", wave-1), ("攻击速度", min(50, 3*wave+5)),
                          ("护甲", wave//2), ("最大生命值", 18+2*wave),
                          ("速度", 12 if wave>=9 else 8)):
            if stats.get(key,999) < goal:
                weak.append(key)
        if max(stats.get("生命窃取",99),stats.get("生命再生",99)) < 4:
            weak.append("回复")
    urgent_shop = bool(weak) and wave in (10,11,14,15,16,17,18)
    search = urgent_shop or (bool(weak) and has_bank and wave>=7)
    immobile = (wave in (10,11) and weapons_owned==6 and
                0 < stats.get("最大生命值",99) < 38 and stats.get("速度",99) < 6)
    if search and has_bank and gold is not None:
        # A 95g item must still fit after the reroll, but an additional
        # 20% reserve can strand the build without HP or movement.
        if immobile:
            piggy_reserve = min(30,piggy_reserve)
            piggy_emergency = True
        # 20% of opening balance at most before high-risk fights.
        initial = bank.get("opening",gold)
        piggy_reserve = min(piggy_reserve, min(160, initial//5) if urgent_shop
                            else min(300, initial*2//5))
    return Budget(piggy_reserve, piggy_emergency, weak, urgent_shop, search, immobile)
