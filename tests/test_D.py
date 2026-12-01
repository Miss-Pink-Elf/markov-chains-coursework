"""Тесты для построения весовой матрицы D и обратной D^{-1}."""
import numpy as np
from markov_tools import build_D, build_D_inv


def test_D_times_D_inv_is_identity():
    """Проверка: D @ D^{-1} = I (обратная матрица найдена верно)."""
    d = [1.0, 2.0, 4.0, 8.0]
    D = build_D(d)
    D_inv = build_D_inv(d)
    assert np.allclose(D @ D_inv, np.eye(len(d))), "Произведение D и D^{-1} не равно единичной матрице"


def test_D_is_upper_triangular():
    """Проверка структуры: D[i, j] = d_i при j >= i, иначе 0."""
    d = [1.0, 2.0, 4.0]
    D = build_D(d)
    assert np.allclose(np.tril(D, -1), 0), "Матрица D не является верхнетреугольной"
    for i in range(3):
        for j in range(i, 3):
            assert D[i, j] == d[i]




