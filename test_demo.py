import copy
import unittest

from demo import ACTIONS, ALPHA, Scenario, best_action, evaluate, play, scenarios, step, train, update


class LandingTests(unittest.TestCase):
    def test_terminal_rewards(self):
        self.assertEqual(step((1, 1), -1, 0), ((0, 0), 1.0, True, True))
        self.assertEqual(step((1, 1), 0, 0), ((1, 0), -1.0, True, False))
        self.assertEqual(step((5, 4), 1, 0), ((6, 3), -1.0, True, False))

    def test_transition_and_episode_length(self):
        self.assertEqual(step((1, 3), 0, -1), ((0, 2), -.03, False, False))
        reward, success = play(Scenario(1, (0,) * 6), lambda state: -1 if state[0] else 0)
        self.assertTrue(success)
        self.assertAlmostEqual(reward, 1 - .03 * 5)
        with self.assertRaises(ValueError):
            step((0, 0), 0, 0)

    def test_q_update_uses_terminal_reward(self):
        q = {(0, 0): [99.0] * 3}
        update(q, (1, 1), -1, 1.0, (0, 0), True)
        self.assertEqual(q[(1, 1)][ACTIONS.index(-1)], ALPHA)
        self.assertEqual(best_action(q, (1, 1)), -1)

    def test_scenarios_reproducible_and_independent_seed(self):
        self.assertEqual(list(scenarios(10, 13)), list(scenarios(10, 13)))
        self.assertNotEqual(list(scenarios(10, 13)), list(scenarios(10, 1301)))

    def test_training_repeatability_and_real_updates(self):
        q, history = train(1000, seed=13, block=400)
        self.assertEqual((q, history), train(1000, seed=13, block=400))
        self.assertEqual([row[1] for row in history], [400, 400, 200])
        self.assertTrue(any(v != 0 for values in q.values() for v in values))
        self.assertTrue(all(0 <= row[2] <= 1 for row in history))

    def test_frozen_evaluation_and_random_baseline(self):
        q, _ = train(4000)
        before = copy.deepcopy(q)
        result = evaluate(q, 400, 1301)
        self.assertEqual(q, before)
        self.assertEqual(result, evaluate(q, 400, 1301))
        for score in result.values():
            self.assertEqual(score["episodes"], 400)
            self.assertEqual(score["success_rate"], score["successes"] / 400)
            self.assertTrue(-1.15 <= score["mean_reward"] <= 1)
        self.assertGreater(result["Learned Q-table"]["success_rate"], result["Random"]["success_rate"])

    def test_nonterminal_update_bootstraps(self):
        q = {(0, 2): [0.0, .5, .2]}
        update(q, (1, 3), -1, -.03, (0, 2), False)
        self.assertAlmostEqual(q[(1, 3)][1], ALPHA * (-.03 + .95 * .5))


if __name__ == "__main__":
    unittest.main()
