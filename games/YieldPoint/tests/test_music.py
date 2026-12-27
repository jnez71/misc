"""Check the score directly, independent of mixer device and frame timing."""
import unittest

import numpy as np

from yieldpoint.music import BEAT, Score


class Soundtrack(unittest.TestCase):
    def test_yard_keeps_ringing_across_beats_and_ignores_wave(self):
        score = Score(yard=True)
        reference = Score(yard=True)
        previous = 0
        for _ in range(8):
            block = score.render(10)
            self.assertEqual(block.shape, (BEAT, 2))
            self.assertEqual(block.dtype, np.int16)
            np.testing.assert_array_equal(block, reference.render(1))
            self.assertGreater(block.std(), 1000)
            self.assertLess(abs(block[0].astype(int)-previous).max(), 2500)
            previous = block[-1]

    def test_each_wave_changes_the_arrangement_through_ten(self):
        def first_phrase(wave):
            score = Score()
            # The change at wave eight is a response in the second bar.
            return np.concatenate([score.render(wave) for _ in range(8)])

        previous = first_phrase(1)
        for wave in range(2, 11):
            with self.subTest(wave=wave):
                phrase = first_phrase(wave)
                self.assertFalse(np.array_equal(previous, phrase))
                previous = phrase
        np.testing.assert_array_equal(previous, first_phrase(20))
