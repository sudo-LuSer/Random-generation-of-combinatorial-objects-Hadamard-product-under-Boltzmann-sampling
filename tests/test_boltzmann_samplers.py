import unittest

import numpy as np

from python_code.boltzmann_samplers import (
    binary_tree,
    binary_tree_size,
    dyck_word,
    dyck_word_size,
    fibonacci_word,
    random_walk,
    random_walk_size,
)


class TestBoltzmannSamplers(unittest.TestCase):
    def test_zero_parameter_generates_empty_objects(self):
        rng = np.random.default_rng(123)
        self.assertIsNone(binary_tree(0.0, rng))
        self.assertEqual(fibonacci_word(0.0, rng), "")
        self.assertEqual(random_walk(0.0, rng), "")
        self.assertEqual(dyck_word(0.0, rng), "")

    def test_fibonacci_words_contain_no_adjacent_a(self):
        rng = np.random.default_rng(12)
        for _ in range(300):
            word = fibonacci_word(0.55, rng)
            self.assertNotIn("aa", word)

    def test_generated_dyck_words_are_balanced(self):
        rng = np.random.default_rng(81)
        for _ in range(100):
            word = dyck_word(0.35, rng)
            self.assertEqual(dyck_word_size(word), len(word))
            depth = 0
            for symbol in word:
                depth += 1 if symbol == "(" else -1
                self.assertGreaterEqual(depth, 0)
            self.assertEqual(depth, 0)

    def test_size_functions(self):
        self.assertEqual(binary_tree_size(None), 0)
        self.assertEqual(binary_tree_size((None, (None, None))), 2)
        self.assertEqual(random_walk_size("RULD"), 4)

    def test_boltzmann_parameters_are_checked(self):
        with self.assertRaises(ValueError):
            binary_tree(0.25)
        with self.assertRaises(ValueError):
            fibonacci_word(0.7)
        with self.assertRaises(ValueError):
            random_walk(0.25)
        with self.assertRaises(ValueError):
            dyck_word(0.5)


if __name__ == "__main__":
    unittest.main()
