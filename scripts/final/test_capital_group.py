"""Check the shared market, scheduler and equilibrium."""

import unittest

from capital_cycle import State
from capital_group import N, allocate, one_shot_payoffs, simulate


class CapitalGroupTests(unittest.TestCase):
    def test_market_conservation(self):
        self.assertEqual(allocate([4, 4], 4), [2, 2])
        self.assertEqual(allocate([8, 4], 4), [3, 1])
        self.assertEqual(allocate([0, 1, 5], 10), [0, 1, 5])
        for supplies in ([1, 2, 3], [0, 0, 0], [1, 1, 1, 1]):
            for demand in range(12):
                sold = allocate(list(supplies), demand)
                self.assertEqual(sum(sold), min(sum(supplies), demand))
                self.assertTrue(all(0 <= a <= b for a, b in zip(sold, supplies)))

    def test_one_round_equilibrium(self):
        expected = [(0, 0), (1, 1), (2, 2), (2, 0), (3, 1)]
        for firm in (0, N // 2, N - 1):
            self.assertEqual(one_shot_payoffs(firm=firm), expected)
        sync, sync_states = simulate("equilibrium", "sync", 1)
        phased, phased_states = simulate("equilibrium", "phased", 1)
        self.assertEqual(sync, phased)
        self.assertEqual(sync[0].produced, 2 * N)
        self.assertEqual(sync[0].sold, 2 * N)
        self.assertEqual(sync_states, [State(12, 4, 0)] * N)
        self.assertEqual(phased_states, sync_states)

    def test_shock_and_credit_have_same_initial_and_demand(self):
        baseline, _ = simulate("shock", "phased", 2)
        credit, _ = simulate("shock_credit", "phased", 2)
        self.assertEqual(baseline[0], credit[0])
        self.assertEqual(baseline[1].produced, 4 * N)
        self.assertEqual(credit[1].produced, 4 * N + N // 4)
        self.assertEqual(baseline[1].sold, 4 * N)
        self.assertEqual(credit[1].sold, 4 * N)
        self.assertEqual(credit[1].inventory - baseline[1].inventory, N // 4)
        self.assertEqual(credit[1].debt - baseline[1].debt, N // 4)
        self.assertEqual(credit[1].cash - baseline[1].cash, -N // 4)

    def test_phased_and_sync_comparison_with_matched_market(self):
        sync, sync_states = simulate("shock_credit", "sync", 2)
        phased, phased_states = simulate("shock_credit", "phased", 2)
        self.assertEqual(sync, phased)
        self.assertEqual(sync_states, phased_states)

    def test_periodic_production_is_not_cash_equilibrium(self):
        rows, _ = simulate("periodic", "phased", 5)
        self.assertEqual([s.produced // N for s in rows], [4, 5, 4, 3, 4])
        self.assertEqual([s.inventory // N for s in rows], [0, 1, 1, 0, 0])
        self.assertEqual(rows[3].cash - 12 * N, 10 * N)
        sync, sync_states = simulate("periodic", "sync", 5)
        phased, phased_states = simulate("periodic", "phased", 5)
        self.assertEqual(sync, phased)
        self.assertEqual(sync_states, phased_states)


if __name__ == "__main__":
    unittest.main()
