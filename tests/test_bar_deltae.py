import io
import unittest
from unittest import mock

import numpy

from feprest import bar_deltae


class ParseDeltaeTests(unittest.TestCase):
    def test_restart_keeps_latest_monotonic_segment(self):
        stream = io.StringIO(
            "@ title test\n"
            "100.000000 0 1.0 1 2.0\n"
            "200.000000 0 3.0 1 4.0\n"
            "100.000000 0 5.0 1 6.0\n"
            "200.000000 0 7.0 1 8.0\n"
        )
        self.assertEqual(
            bar_deltae.parse_deltae([stream]),
            [
                (100.0, 0, 5.0),
                (100.0, 1, 6.0),
                (200.0, 0, 7.0),
                (200.0, 1, 8.0),
            ],
        )

    def test_later_file_replaces_overlapping_frames(self):
        first = io.StringIO(
            "100.000000 0 1.0 1 2.0\n"
            "200.000000 0 3.0 1 4.0\n"
        )
        second = io.StringIO(
            "200.000000 0 30.0 1 40.0\n"
            "300.000000 0 50.0 1 60.0\n"
        )
        records = bar_deltae.parse_deltae([first, second])
        self.assertEqual([record[0] for record in records[::2]], [100.0, 200.0, 300.0])
        self.assertEqual(records[2], (200.0, 0, 30.0))

    def test_recovers_complete_suffix_and_skips_incomplete_line(self):
        stream = io.StringIO(
            "truncated data 100.000000 0 1.5 1 2.5\n"
            "200.000000 0 3.5 1\n"
            "300.000000 0 4.5 1 5.5\n"
        )
        self.assertEqual(
            bar_deltae.parse_deltae([stream]),
            [
                (100.0, 0, 1.5),
                (100.0, 1, 2.5),
                (300.0, 0, 4.5),
                (300.0, 1, 5.5),
            ],
        )

    def test_subsample_and_max_time_are_applied_after_restart_selection(self):
        stream = io.StringIO(
            "100.000000 0 1.0 1 2.0\n"
            "200.000000 0 3.0 1 4.0\n"
            "300.000000 0 5.0 1 6.0\n"
        )
        self.assertEqual(
            bar_deltae.parse_deltae([stream], subsample=2, max_time=250.0),
            [(100.0, 0, 1.0), (100.0, 1, 2.0)],
        )


class BarTests(unittest.TestCase):
    def setUp(self):
        self.left_self = bar_deltae.SimEval(0, 0)
        self.left_cross = bar_deltae.SimEval(0, 1)
        self.right_cross = bar_deltae.SimEval(1, 0)
        self.right_self = bar_deltae.SimEval(1, 1)

    def test_unequal_replica_counts_are_passed_to_mbar(self):
        times = {
            self.left_self: numpy.array([1.0, 2.0, 3.0]),
            self.left_cross: numpy.array([1.0, 2.0, 3.0]),
            self.right_cross: numpy.array([1.0, 2.0]),
            self.right_self: numpy.array([1.0, 2.0]),
        }
        energies = {
            self.left_self: numpy.array([1.0, 2.0, 3.0]),
            self.left_cross: numpy.array([2.0, 3.0, 4.0]),
            self.right_cross: numpy.array([4.0, 5.0]),
            self.right_self: numpy.array([5.0, 6.0]),
        }

        class FakeMBAR:
            received = None

            def __init__(self, u_kn, n_k, verbose=False):
                FakeMBAR.received = (u_kn.copy(), n_k.copy(), verbose)

            def getFreeEnergyDifferences(self, **_kwargs):
                return (numpy.array([[0.0, 1.25], [-1.25, 0.0]]),)

        with mock.patch.object(bar_deltae.pymbar, "MBAR", FakeMBAR):
            result = bar_deltae.bar(energies, times, 2, 0.0, 3.0, False)

        self.assertEqual(result, 1.25)
        self.assertEqual(FakeMBAR.received[0].shape, (2, 5))
        numpy.testing.assert_array_equal(FakeMBAR.received[1], [3, 2])

    def test_mismatched_evaluation_times_are_rejected(self):
        times = {
            self.left_self: numpy.array([1.0, 2.0]),
            self.left_cross: numpy.array([1.0, 3.0]),
            self.right_cross: numpy.array([1.0, 2.0]),
            self.right_self: numpy.array([1.0, 2.0]),
        }
        energies = {key: numpy.ones(2) for key in times}
        with self.assertRaisesRegex(ValueError, "Mismatched evaluation times"):
            bar_deltae.bar(energies, times, 2, 0.0, 2.0, False)

    def test_pymbar_four_api_is_supported(self):
        times = {
            self.left_self: numpy.array([1.0]),
            self.left_cross: numpy.array([1.0]),
            self.right_cross: numpy.array([1.0]),
            self.right_self: numpy.array([1.0]),
        }
        energies = {key: numpy.ones(1) for key in times}

        class FakeMBAR:
            def __init__(self, *_args, **_kwargs):
                pass

            def compute_free_energy_differences(self, **_kwargs):
                return {"Delta_f": numpy.array([[0.0, 0.75], [-0.75, 0.0]])}

        with mock.patch.object(bar_deltae.pymbar, "MBAR", FakeMBAR):
            result = bar_deltae.bar(energies, times, 2, 0.0, 1.0, False)
        self.assertEqual(result, 0.75)

    def test_common_bounds_use_all_replicas(self):
        times = {
            bar_deltae.SimEval(0, 0): numpy.array([0.0, 10.0]),
            bar_deltae.SimEval(1, 1): numpy.array([2.0, 8.0]),
            bar_deltae.SimEval(2, 2): numpy.array([1.0, 9.0]),
        }
        self.assertEqual(bar_deltae.common_time_bounds(times, 3), (2.0, 8.0))

    def test_final_estimate_uses_common_time_range(self):
        sampled = {
            bar_deltae.SimEval(0, 0): numpy.arange(0.0, 11.0),
            bar_deltae.SimEval(1, 1): numpy.arange(2.0, 9.0),
        }
        with mock.patch.object(bar_deltae, "bar", return_value=2.0) as run_bar:
            result = bar_deltae.compute_final_estimate(
                {}, sampled, 2, split=2, temp=300.0,
                equilibration_time=None, tmax_cutoff=8.0,
            )
        self.assertEqual(result["t_start_ps"], 5.0)
        self.assertEqual(result["t_end_ps"], 8.0)
        self.assertEqual(result["min_chunk_frames"], 1)
        self.assertEqual(run_bar.call_count, 2)

    def test_cutoff_parser_sorts_and_deduplicates(self):
        self.assertEqual(
            bar_deltae._parse_cutoffs("300, 100,300,200"),
            [100.0, 200.0, 300.0],
        )


if __name__ == "__main__":
    unittest.main()
