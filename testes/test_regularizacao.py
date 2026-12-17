import numpy as np
import pytest

from src.otimizar import penalizar


@pytest.mark.parametrize("l1,l2", [(0, 0), (0.01, 0), (0, 0.03), (0.01, 0.03)])
def test_gradiente_por_diferencas_finitas(l1, l2):
    valores = [
        np.array([[1.0, -3.0], [0.0, 2.0]]),
        np.array([2.0, -1.0]),
        np.array([0.2, -0.4]),
        np.array([0.3]),
    ]
    grad = [np.ones_like(x) for x in valores]
    penalizar(grad, valores, l1, l2)

    def custo():
        return sum(
            l1 * np.abs(valores[j]).sum() + l2 * (valores[j] ** 2).sum() for j in (0, 2)
        )

    h = 1e-6
    for w, g in zip(valores, grad, strict=True):
        for i in np.ndindex(w.shape):
            original = w[i]
            w[i] = original + h
            maior = custo()
            w[i] = original - h
            menor = custo()
            w[i] = original
            assert g[i] == pytest.approx(1 + (maior - menor) / (2 * h), abs=1e-8)
