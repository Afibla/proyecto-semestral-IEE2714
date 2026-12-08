# compatibilidad.py
# Medida de disimilitud entre parches basada en gradientes
# ("Mahalanobis Gradient Compatibility"), adaptada a la falta d de píxeles.
#
# Convención:  D_horiz[i, j] = costo de poner el parche i a la IZQUIERDA de j
#              D_vert[i, j]  = costo de poner el parche i ARRIBA de j
# Diagonal = +inf (un parche no puede ser vecino de sí mismo).

import numpy as np

def _estadisticas_gradiente(G, reg):
    """
    G: (N, L, 3) gradientes de borde de cada parche.
    Devuelve media (N, 3) y matriz de blanqueo W (N, 3, 3) tal que
    ||(x - mu) @ W||^2 = (x - mu) S^-1 (x - mu)^T  (distancia de Mahalanobis).
    """
    N = G.shape[0]
    mu = G.mean(axis=1) # mu = (N, 3)
    Gc = G - mu[:, None, :] # centrado, cuanto difiere cada gradiente del promedio
    # Matriz de covarianza (N, 3, 3) = E[Gc^T Gc] / L
    # diag de S = varianza de cada canal (color), off-diag = covarianza entre canales
    S = np.einsum("nli,nlj->nij", Gc, Gc) / max(G.shape[1] - 1, 1)
    S = S + reg * np.eye(3)[None] # regularización para evitar división por cero
    W = np.empty_like(S)
    for n in range(N):
        W[n] = np.linalg.cholesky(np.linalg.inv(S[n]))
    return mu, W


def _mgc_izq_der(P, d, reg=1.0):
    """
    P: (N, H, W, 3) float. Costo de poner i a la izquierda de j.
    """
    N = P.shape[0]
    gap = d + 1.0

    ult = P[:, :, -1, :] # última columna de cada parche (N,H,3)
    pri = P[:, :, 0, :]  # primera columna (N,H,3)

    # Gradientes internos en la dirección izquierda -> derecha
    G_izq = P[:, :, -1, :] - P[:, :, -2, :]   # lado derecho del parche izquierdo
    G_der = P[:, :, 1, :] - P[:, :, 0, :]     # lado izquierdo del parche derecho

    # Cambio promedio y cuánto varía
    mu_L, W_L = _estadisticas_gradiente(G_izq, reg)
    mu_R, W_R = _estadisticas_gradiente(G_der, reg)

    D_LR = np.empty((N, N))
    D_RL = np.empty((N, N))
    for i in range(N):
        # Gradiente cruzando la costura si i está a la izquierda de cada j
        X = (pri - ult[i][None]) / gap # (N,H,3)
        Z = (X - mu_L[i]) @ W_L[i] # cuanto difiere del gradiente promedio y reescala según la varianza
        D_LR[i, :] = np.mean(np.sum(Z * Z, axis=2), axis=1)
    for j in range(N):
        # Gradiente cruzando la costura si cada i está a la izquierda de j
        X = (pri[j][None] - ult) / gap               # (N,H,3)
        Z = (X - mu_R[j]) @ W_R[j]
        D_RL[:, j] = np.mean(np.sum(Z * Z, axis=2), axis=1)

    D = D_LR + D_RL
    np.fill_diagonal(D, np.inf)
    return D


def calcular_matrices_mgc(parches, d, reg=1.0):
    """
    parches: (N, ph, pw, 3) uint8 o float.
    d: interleave estimado (0, 1, 3 o 5).
    Devuelve (D_horiz, D_vert), ambas (N, N).
    """
    P = parches.astype(np.float64)
    D_horiz = _mgc_izq_der(P, d, reg)
    # Vertical = horizontal sobre los parches transpuestos (filas <-> columnas)
    D_vert = _mgc_izq_der(P.transpose(0, 2, 1, 3), d, reg)
    return D_horiz, D_vert
