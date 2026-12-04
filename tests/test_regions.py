"""Tests for speech-region packing in the block cutter."""
# pyright: reportPrivateUsage=false
# The region packing is exercised through the cutter's internal state on purpose:
# seeding spans directly keeps the test deterministic and free of a VAD model.

import unittest

import numpy as np

from notesai.diar import BlockCutter, _CutterState

RATE = 16000


def make_cutter(cap_s: float, pad_s: float, spans: list[tuple[float, float]], total_s: float):
    """Build a cutter with pre-classified spans, so no VAD model is needed."""
    cutter = object.__new__(BlockCutter)
    cutter.rate = RATE
    cutter.window = 512
    cutter.vad = None
    cutter.target = int(12 * RATE)
    cutter.hard_max = int(cap_s * RATE)
    cutter.min_silence = int(0.6 * RATE)
    cutter.merge_gap = int(1.0 * RATE)
    cutter.region_cap = int(cap_s * RATE)
    cutter.region_pad = int(pad_s * RATE)
    cutter._states = {
        "final": _CutterState(
            audio=np.zeros(int(total_s * RATE), dtype=np.float32),
            total=int(total_s * RATE),
            spans=[(int(start * RATE), int(end * RATE)) for start, end in spans],
        )
    }
    return cutter


class RegionTests(unittest.TestCase):
    def test_gap_that_fits_a_window_is_absorbed(self) -> None:
        cutter = make_cutter(30.0, 0.25, [(0.0, 8.0), (12.0, 20.0)], 200.0)
        regions = cutter.regions("final")
        self.assertEqual(len(regions), 1)
        start, end = regions[0]
        self.assertEqual(start / RATE, 0.0)
        self.assertAlmostEqual(end / RATE, 20.25, places=3)

    def test_gap_too_wide_is_cut_out(self) -> None:
        cutter = make_cutter(30.0, 0.25, [(0.0, 8.0), (40.0, 48.0)], 200.0)
        regions = cutter.regions("final")
        self.assertEqual(len(regions), 2)
        self.assertAlmostEqual(regions[0][1] / RATE, 8.25, places=3)
        self.assertAlmostEqual(regions[1][0] / RATE, 39.75, places=3)

    def test_continuous_speech_is_split_at_the_cap(self) -> None:
        cutter = make_cutter(30.0, 0.0, [(0.0, 70.0)], 200.0)
        regions = cutter.regions("final")
        self.assertEqual([end - start for start, end in regions], [30 * RATE, 30 * RATE, 10 * RATE])

    def test_padding_is_clamped_to_the_audio(self) -> None:
        cutter = make_cutter(30.0, 0.5, [(0.0, 2.0), (199.0, 200.0)], 200.0)
        regions = cutter.regions("final")
        self.assertEqual(regions[0][0], 0)
        self.assertEqual(regions[-1][1], 200 * RATE)

    def test_regions_shorter_than_half_a_second_are_dropped(self) -> None:
        cutter = make_cutter(30.0, 0.0, [(5.0, 5.3)], 200.0)
        self.assertEqual(cutter.regions("final"), [])

    def test_unknown_channel_has_no_regions(self) -> None:
        cutter = make_cutter(30.0, 0.25, [(0.0, 5.0)], 200.0)
        self.assertEqual(cutter.regions("mic"), [])


if __name__ == "__main__":
    unittest.main()
