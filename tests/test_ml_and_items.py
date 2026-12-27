import unittest
from functools import partial
import numpy as np

from cv_bot.item_db import ITEM_DB, lookup_item
from cv_bot.carbon_planner import CarbonPlanner
from cv_bot.carbon_shop import CarbonShopBrain
from cv_bot.weapons import slingshot_clear_time
from ml_evasion.equivariant_features import EQ_DIM, obs102_to_equivariant_8x42
from ml_evasion.neural_planner import NeuralEvasionBrain


class MlAndItemDbTests(unittest.TestCase):
    def test_wiki_item_db_coverage(self):
        self.assertGreaterEqual(len(ITEM_DB), 230)
        for name in ("跳弹", "猪猪存钱罐", "花园", "萌萌猴", "鱼饵", "触手"):
            entry = lookup_item(name)
            self.assertIsNotNone(entry, f"Missing Wiki item {name}")

    def test_equivariant_transform_and_neural_trio(self):
        obs = np.zeros(142, dtype=np.float32)
        eq = obs102_to_equivariant_8x42(obs)
        self.assertEqual(eq.shape, (8, EQ_DIM))
        brain = NeuralEvasionBrain(mode="champion")
        self.assertGreaterEqual(len(brain.models), 1)
        mask = np.ones(9, dtype=np.float32)
        act_idx = brain.act_from_obs(obs, mask)
        self.assertIn(act_idx, range(9))

    def test_strategy_di_factories(self):
        make_planner = partial(CarbonPlanner, use_neural=True, clear_time=slingshot_clear_time)
        pln = make_planner()
        self.assertIs(pln._clear_time, slingshot_clear_time)
        self.assertIn("budget", CarbonShopBrain.__init__.__code__.co_varnames)
