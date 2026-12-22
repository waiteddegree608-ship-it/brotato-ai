import unittest
from cv_bot.economy import ranger_budget, savings_target


class EconomyTests(unittest.TestCase):
    def test_run72(self):
        state = {}
        stats = dict(最大生命值=32, 速度=0, 远程伤害=15, 攻击速度=45, 护甲=9, 生命窃取=4)
        for gold in (499, 173):
            decision = ranger_budget(state, True, 10, stats, 6, gold)
            self.assertTrue(decision.immobile and decision.search)
            self.assertEqual(decision.reserve, 30)
            self.assertEqual(state["opening"], 499)
        self.assertGreaterEqual(gold, decision.reserve + 95 + 15)

    def test_release(self):
        state = {"wave": 18, "left": 130}
        self.assertEqual(savings_target(state, 19, {}, 500)[0], 0)
