import unittest
from dataclasses import replace
from cv_bot.strategy import Strategy
from cv_bot.weapons import choose_merge, slingshot_value, slingshot_clear_time


class CoreTests(unittest.TestCase):
    def test_selection_is_character_specific(self):
        p = Strategy("demo", (100, 200), ((300, 400),), object, object, object)
        self.assertEqual([pt for pt, _ in p.selections()], [(100,200),(300,400)])
        self.assertEqual(list(replace(p, starting_weapons=()).selections()), [((100,200), .85)])
        with self.assertRaises(ValueError):
            replace(p, character=(1280, 0))

    def test_missing_funds_never_premerge(self):
        for g in [None, 37]:
            self.assertEqual(choose_merge({2:6},1,float,gold=g,price=38,
                                          allow_blue_refill=True).action, "skip")

    def test_direct_upgrade(self):
        m=choose_merge({1:1,4:5},1,float,gold=10,price=10)
        self.assertEqual((m.action,m.tier),("direct",1))

    def test_historical_white_offers(self):
        val=lambda t: slingshot_value(t,7)
        for slots,action in [({2:6},"pair"),({2:1,3:5},"skip")]:
            m=choose_merge(slots,1,val,gold=134,price=37,allow_blue_refill=True)
            self.assertEqual(m.action,action)

    def test_blocked_or_invalid_slots(self):
        self.assertEqual(choose_merge({2:6},1,float,gold=60,price=20,
                                     blocked={2},allow_blue_refill=True).action,"skip")
        with self.assertRaises(ValueError):
            choose_merge({2:5},1,float,gold=60,price=20)

    def test_ttk_sensitive_to_damage(self):
        slow=slingshot_clear_time(11,{},6,{})[0]
        self.assertLess(slingshot_clear_time(11,{"远程伤害":10},6,{})[0],slow)
