import unittest
import numpy as np

from python_basics import (
    count_vowels, has_unique_characters, count_one_bits,
    multiplicative_persistence, mse, prime_factorization, pyramid,
    is_balanced_number,
)
from numpy_tasks import (
    sum_prod, binarize, unique_rows, unique_columns, matrix_statistics,
    chess, draw_rectangle, draw_ellipse, analyze_time_series, one_hot,
)
from grader_contracts.python_basics import TextInput, PositiveIntegerInput, VectorPairInput
from grader_contracts.numpy_tasks import (
    MatrixVectorBatchInput, BinarizeInput, MatrixInput, RandomMatrixInput,
    ChessInput, RectangleInput, EllipseInput, TimeSeriesInput, OneHotInput,
)


class TestPythonBasics(unittest.TestCase):
    def test_count_vowels(self):
        self.assertEqual(count_vowels(TextInput("Education")), 5)
        self.assertEqual(count_vowels(TextInput("rhythm")), 0)
        self.assertEqual(count_vowels(TextInput("")), 0)

    def test_unique(self):
        self.assertTrue(has_unique_characters(TextInput("abc")))
        self.assertFalse(has_unique_characters(TextInput("abca")))
        self.assertTrue(has_unique_characters(TextInput("")))

    def test_bits_and_persistence(self):
        self.assertEqual(count_one_bits(PositiveIntegerInput(13)), 3)
        self.assertEqual(count_one_bits(PositiveIntegerInput(1)), 1)
        self.assertEqual(multiplicative_persistence(PositiveIntegerInput(39)), 3)
        self.assertEqual(multiplicative_persistence(PositiveIntegerInput(4)), 0)

    def test_mse(self):
        self.assertEqual(mse(VectorPairInput([1, 2, 3], [2, 2, 1])), 5 / 3)

    def test_factorization(self):
        self.assertEqual(prime_factorization(PositiveIntegerInput(86240)), "(2**5)(5)(7**2)(11)")
        self.assertEqual(prime_factorization(PositiveIntegerInput(1)), "")

    def test_pyramid_and_balance(self):
        self.assertEqual(pyramid(PositiveIntegerInput(14)), 3)
        self.assertEqual(pyramid(PositiveIntegerInput(15)), "It is impossible")
        self.assertTrue(is_balanced_number(PositiveIntegerInput(1234006)))
        self.assertFalse(is_balanced_number(PositiveIntegerInput(123456)))


class TestNumpyTasks(unittest.TestCase):
    def test_sum_prod(self):
        matrices = np.array([[[1, 0], [0, 1]], [[2, 0], [0, 2]]])
        vectors = np.array([[[1], [2]], [[3], [4]]])
        np.testing.assert_array_equal(sum_prod(MatrixVectorBatchInput(matrices, vectors)), [[7], [10]])

    def test_binarize_and_unique(self):
        matrix = np.array([[0, 2, 2], [1, 1, 3]])
        np.testing.assert_array_equal(binarize(BinarizeInput(matrix, 1)), [[0, 1, 1], [0, 0, 1]])
        self.assertEqual(unique_rows(MatrixInput(matrix)), [[0, 2], [1, 3]])
        self.assertEqual(unique_columns(MatrixInput(matrix)), [[0, 1], [1, 2], [2, 3]])

    def test_statistics_and_chess(self):
        stats = matrix_statistics(RandomMatrixInput(3, 4, seed=10))
        self.assertEqual(stats.matrix.shape, (3, 4))
        np.testing.assert_allclose(stats.row_means, stats.matrix.mean(axis=1))
        np.testing.assert_array_equal(chess(ChessInput(2, 3, 0, 1)), [[0, 1, 0], [1, 0, 1]])

    def test_images(self):
        rect = draw_rectangle(RectangleInput(2, 2, 4, 4, (255, 0, 0), (0, 0, 0)))
        self.assertEqual(rect.shape, (4, 4, 3))
        self.assertTrue(np.all(rect[1:3, 1:3] == (255, 0, 0)))
        ellipse = draw_ellipse(EllipseInput(1, 1, 3, 3, (255, 0, 0), (0, 0, 0)))
        self.assertTrue(np.all(ellipse[1, 1] == (255, 0, 0)))

    def test_time_series(self):
        result = analyze_time_series(TimeSeriesInput([1, 3, 2, 4, 1], 2))
        np.testing.assert_array_equal(result.local_maxima_indices, [1, 3])
        np.testing.assert_array_equal(result.local_minima_indices, [2])
        np.testing.assert_allclose(result.moving_average, [2, 2.5, 3, 2.5])

    def test_one_hot(self):
        expected = [[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]]
        np.testing.assert_array_equal(one_hot(OneHotInput([0, 2, 3, 0])), expected)
        self.assertEqual(one_hot(OneHotInput([], 4)).shape, (0, 4))


if __name__ == "__main__":
    unittest.main()
