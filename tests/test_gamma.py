"""Тесты для логарифмической нормы, параметра beta и свойств матриц."""
import numpy as np
from markov_tools import log_norm, is_essentially_nonneg, analyze
from examples import example_MM1, example_MMNN, example_class6


def test_log_norm_diagonal():
    """Проверка: для диагональной матрицы gamma = max(диагонали)."""
    B = np.diag([-1.0, -3.0, -2.0])
    assert log_norm(B) == -1.0


def test_log_norm_manual():
    """Проверка ручного расчета логарифмической нормы."""
    B = np.array([[-2, 1], [3, -5]], dtype=float)
    # Столбец 0: -2 + 3 = 1
    # Столбец 1: -5 + 1 = -4
    # Максимум = 1
    assert log_norm(B) == 1.0


def test_is_essentially_nonneg():
    """Проверка свойства существенной неотрицательности."""
    B_good = np.array([[-1, 2], [3, -4]], dtype=float)
    B_bad = np.array([[-1, -2], [3, -4]], dtype=float)
    assert is_essentially_nonneg(B_good) is True
    assert is_essentially_nonneg(B_bad) is False


def test_MM1_beta_asimptotic():
    """Проверка значения beta для M/M/1 с асимптотическими весами."""
    A, d = example_MM1(lam=1.0, mu=4.0, S=5)
    res = analyze(A, d, verbose=False)
    assert abs(res['beta'] - 1.0) < 1e-10, "Значение beta не совпадает с теоретическим"


def test_B_star_essentially_nonneg_MM1():
    """Проверка, что B** для M/M/1 существенно неотрицательна."""
    A, d = example_MM1(lam=1.0, mu=4.0, S=5)
    res = analyze(A, d, verbose=False)
    assert res['ess_nonneg'] is True, "Матрица B** не является существенно неотрицательной"


def test_column_sums_zero():
    """Проверка закона сохранения вероятности: сумма по столбцу A равна 0."""
    models = [
        example_MM1(S=4),
        example_MMNN(N=3),
        example_class6(S=4)
    ]
    for A, _ in models:
        col_sums = np.sum(A, axis=0)
        assert np.allclose(col_sums, 0, atol=1e-10), "Сумма элементов столбца матрицы A не равна нулю"

