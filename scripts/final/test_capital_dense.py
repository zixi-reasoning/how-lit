"""Tests for exact full connectivity and the illustrative peer intervention."""

import unittest

import numpy as np

from capital_dense import (
    N,
    adjacency,
    complete_link_segments,
    equilibrium_response,
    peer_sums,
    simulate_peer_shock,
)
from capital_cycle import State


class CapitalDenseTests(unittest.TestCase):
    def test_full_size_matrix(self):
        matrix = adjacency()
        self.assertEqual(matrix.shape, (8192, 8192))
        self.assertEqual(matrix.dtype, np.uint8)
        self.assertEqual(int(matrix.sum()), N * (N - 1))
        self.assertTrue(np.all(np.diag(matrix) == 0))
        self.assertTrue(np.all(matrix[0, 1:] == 1))
        self.assertTrue(np.all(matrix[1:, 0] == 1))
        response = equilibrium_response()
        self.assertEqual(response.shape, (8192, 8192))
        self.assertEqual(response.dtype, np.int8)
        self.assertEqual(int(response.sum()), -N * (N - 1))
        self.assertTrue(np.all(np.diag(response) == 0))
        self.assertTrue(np.all(response[0, 1:] == -1))

    def test_matrix_free_sum_is_exact(self):
        vector = np.array([2, 0, 3, 1, 7], dtype=np.int64)
        np.testing.assert_array_equal(peer_sums(vector), adjacency(5) @ vector)
        impulse = np.zeros(N, dtype=np.int64)
        impulse[0] = 1
        output = peer_sums(impulse)
        self.assertEqual(int(output[0]), 0)
        self.assertEqual(int(np.count_nonzero(output)), N - 1)

    def test_complete_link_segments(self):
        positions = np.array([(i, 0) for i in range(64)])
        segments = complete_link_segments(positions)
        self.assertEqual(segments.shape, (2016, 2, 2))
        pairs = {(int(segment[0, 0]), int(segment[1, 0])) for segment in segments}
        self.assertEqual(pairs, {(i, j) for i in range(64) for j in range(i + 1, 64)})

    def test_8192_ball_intervention(self):
        baseline = simulate_peer_shock(False)
        shock = simulate_peer_shock(True)
        self.assertEqual(baseline.produced, 2 * N)
        self.assertEqual(baseline.sold, 2 * N)
        self.assertEqual(baseline.affected_peers, 0)
        self.assertEqual(baseline.states, (State(12, 4, 0, 0),) * N)
        self.assertEqual(shock.affected_peers, N - 1)
        self.assertEqual(shock.planned[0], 2)
        self.assertEqual(shock.planned[1:], (1,) * (N - 1))
        self.assertEqual(shock.produced, 2 + N - 1)
        self.assertEqual(shock.sold, shock.produced)
        self.assertEqual(shock.produced - baseline.produced, -(N - 1))
        self.assertEqual(shock.states[0].debt, 1)
        self.assertTrue(all(state.debt == 0 for state in shock.states[1:]))
        self.assertTrue(all(state.cash == 11 for state in shock.states[1:]))

    def test_every_column_of_a_small_response_matrix(self):
        n = 12
        baseline = np.array(simulate_peer_shock(False, n).planned)
        observed = np.column_stack(
            [np.array(simulate_peer_shock(True, n, j).planned) - baseline for j in range(n)]
        )
        np.testing.assert_array_equal(observed, equilibrium_response(n))

    def test_same_equilibrium_can_have_different_responses(self):
        n = 12
        fixed_baseline = simulate_peer_shock(False, n, risk_drop=0)
        stronger_baseline = simulate_peer_shock(False, n, risk_drop=2)
        self.assertEqual(fixed_baseline.states, stronger_baseline.states)
        zero_response = np.column_stack([
            np.array(simulate_peer_shock(True, n, j, risk_drop=0).planned)
            - np.array(fixed_baseline.planned)
            for j in range(n)
        ])
        stronger_response = np.column_stack([
            np.array(simulate_peer_shock(True, n, j, risk_drop=2).planned)
            - np.array(stronger_baseline.planned)
            for j in range(n)
        ])
        np.testing.assert_array_equal(zero_response, np.zeros((n, n), dtype=int))
        np.testing.assert_array_equal(stronger_response, 2 * equilibrium_response(n))

    def test_response_geometry(self):
        n = 12
        response = equilibrium_response(n).astype(np.int64)
        one = np.ones(n, dtype=np.int64)
        transverse = np.array([1, -1] + [0] * (n - 2))
        np.testing.assert_array_equal(response @ one, -(n - 1) * one)
        np.testing.assert_array_equal(response @ transverse, transverse)
        centered = response - response.mean(axis=0, keepdims=True)
        self.assertEqual(np.linalg.matrix_rank(response), n)
        self.assertEqual(np.linalg.matrix_rank(centered), n - 1)
        self.assertAlmostEqual(np.linalg.norm(response[:, 0] - response[:, 1]), np.sqrt(2))

    def test_two_shocks_do_not_superpose(self):
        baseline = simulate_peer_shock(False)
        both = simulate_peer_shock(True, extra_shocks=(1,))
        self.assertEqual(both.planned, (1,) * N)
        self.assertEqual(both.produced, N)
        self.assertEqual(sum(state.debt for state in both.states), 2)
        single_response = equilibrium_response(8).astype(np.int64)
        linear_prediction = np.full(8, 2) + single_response[:, 0] + single_response[:, 1]
        self.assertEqual(linear_prediction[2], 0)
        self.assertEqual(both.planned[2], 1)


if __name__ == "__main__":
    unittest.main()
