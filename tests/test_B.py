"""Тесты для исключения нулевого состояния и бага класса VI."""
import  numpy as np
from markov_tools import compute_B, analyze
from examples import example_MM1, example_class6


def test_compute_B_formula():
    """Проверка формулы (1.2): b_ij = a_ij - a_i0."""
    A = np.array([[-1, 2, 0],
                  [1, -3, 4],
                  [0, 1, -4]], dtype=float)
    B = compute_B(A)
    assert B[0, 0] == A[1, 1] - A[1, 0] # -4
    assert B[0, 1] == A[1, 2] - A[1, 0] # 3
    assert B[1, 0] == A[2, 1] - A[2, 0] # 1
    assert B.shape == (2, 2), "Неверный размер матрицы B"


def test_class6_bug_fixed():
    """Проверка исправления бага в классе VI: A[0,1] должно быть mu + beta."""
    A, _ = example_class6(lam=1.0, mu=4.0, beta_cat=0.5, S=5)
    # mu = 4.0, beta = 0.5, значит a_{0,1} = 4.5
    assert abs(A[0, 1] - 4.5) < 1e-10, "Баг не исправлен: переход гибели перезаписывается катастрофой"


