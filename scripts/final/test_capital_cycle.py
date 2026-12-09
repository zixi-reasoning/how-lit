"""Numerical checks for the capital-cycle examples."""

import unittest

from capital_cycle import State, apply, branches, funding_gap, oscillation, pack, production, unpack


class CapitalCycleTests(unittest.TestCase):
    def test_integer_state_and_conservation(self):
        state = State(12, 4, 0)
        self.assertEqual(unpack(pack(state)), state)
        flow = production(state, 4)
        self.assertEqual((flow.produced, flow.sold), (4, 4))
        self.assertEqual(flow.after_sales, State(16, 4, 0))
        self.assertEqual(apply(state, "produce", 4), flow.after_sales)

    def test_four_paired_branches(self):
        initial, first, cases = branches()
        self.assertEqual(initial, State(12, 4, 0))
        self.assertEqual(first, State(16, 4, 0))
        self.assertEqual(cases[0, 4], State(20, 4, 0))
        self.assertEqual(cases[1, 4], State(15, 5, 1))
        self.assertEqual(cases[0, 2], State(14, 4, 2))
        self.assertEqual(cases[1, 2], State(9, 5, 3))
        gaps = {key: funding_gap(state) for key, state in cases.items()}
        self.assertEqual(gaps, {(0, 4): 0, (0, 2): 0, (1, 4): 0, (1, 2): 1})
        self.assertEqual(gaps[1, 2] - gaps[1, 4] - gaps[0, 2] + gaps[0, 4], 1)

    def test_loan_and_no_loan(self):
        _, _, cases = branches()
        shortage = cases[1, 2]
        without_loan = production(shortage, 4)
        loan = apply(shortage, "borrow", 1)
        with_loan = production(loan, 4)
        self.assertEqual((without_loan.produced, without_loan.after_sales), (4, State(13, 5, 3)))
        self.assertEqual((with_loan.produced, with_loan.after_sales), (5, State(12, 5, 4, 1)))
        self.assertEqual(apply(loan, "produce", 4), with_loan.after_sales)

    def test_four_step_pattern_and_cash_drift(self):
        rows = oscillation(12)
        self.assertEqual([(s.capacity, s.inventory) for s, _, _ in rows[:5]],
                         [(4, 0), (5, 0), (4, 1), (3, 1), (4, 0)])
        self.assertEqual([f.produced for _, f, _ in rows[:8]], [4, 5, 4, 3] * 2)
        self.assertEqual([f.after_sales.inventory for _, f, _ in rows[:8]], [0, 1, 1, 0] * 2)
        for t in range(8):
            self.assertEqual(rows[t + 4][0].cash, rows[t][0].cash + 10)
        self.assertEqual([f.sold for _, f, _ in rows], [4] * 12)


if __name__ == "__main__":
    unittest.main()
