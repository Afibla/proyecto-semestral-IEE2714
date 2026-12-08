# reconstruccion.py
# Arma la imagen de salida a partir de los parches y la matriz P_hat.

import numpy as np

from randomizador import armarMosaico


def _validar(parches, P_hat):
    R, C = P_hat.shape
    N = parches.shape[0]
    if np.any(P_hat < 0) or np.any(P_hat >= N):
        raise ValueError("P_hat contiene índices de parches inválidos")
    if len(np.unique(P_hat)) != R * C:
        raise ValueError("P_hat contiene parches repetidos")


def reconstruir_mosaico(parches, P_hat, alto, ancho, d):
    """
    Salida oficial: imagen reconstruida con las MISMAS dimensiones que el
    mosaico de entrada (alto x ancho), con las franjas de interleave en cero
    y la misma convención geométrica del randomizador (q antes, q+1 después).

    parches: (N, ph, pw, 3) parches extraídos del mosaico (índice k de entrada).
    P_hat:   (R, C), P_hat[r, c] = k  (0-based).
    """
    _validar(parches, P_hat)
    R, C = P_hat.shape
    sh, sw = alto // R, ancho // C
    ordenados = parches[P_hat.ravel()]
    if ordenados.dtype != np.uint8:
        ordenados = np.clip(ordenados, 0, 255).astype(np.uint8)
    return armarMosaico(ordenados, R, C, sh, sw, d)
