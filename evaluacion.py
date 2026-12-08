# evaluacion.py
# Rutina EXTERNA de evaluación: compara P_hat con el ground truth.
# El ensamblador nunca lee el ground truth; este script sólo se usa después.
#
# Convención: ambas matrices en 0-based, P[r, c] = k = r_s*C + c_s
# (P_gt viene de randomizador.generarCaso; P_hat de ensamblador.py, archivo resultado.npz).
#
# Uso:
#   python evaluacion.py --resultado salida/resultado.npz --gt caso_gt.npz

import argparse

import numpy as np


def metricas(P_hat, P_gt):
    """Devuelve (A_pos, A_adj) según la sección 5 del enunciado."""
    P_hat, P_gt = np.asarray(P_hat), np.asarray(P_gt)
    if P_hat.shape != P_gt.shape:
        raise ValueError(f"Dimensiones distintas: {P_hat.shape} vs {P_gt.shape}")
    R, C = P_gt.shape
    a_pos = float(np.mean(P_hat == P_gt))
    # Adyacencias verdaderas (izq->der y arriba->abajo), cada unión contada una vez
    h_gt = set(zip(P_gt[:, :-1].ravel(), P_gt[:, 1:].ravel()))
    v_gt = set(zip(P_gt[:-1, :].ravel(), P_gt[1:, :].ravel()))
    ok = sum(par in h_gt for par in zip(P_hat[:, :-1].ravel(), P_hat[:, 1:].ravel()))
    ok += sum(par in v_gt for par in zip(P_hat[:-1, :].ravel(), P_hat[1:, :].ravel()))
    a_adj = ok / (R * (C - 1) + (R - 1) * C)
    return a_pos, a_adj


def main():
    ap = argparse.ArgumentParser(description="Calcula A_pos y A_adj contra el ground truth.")
    ap.add_argument("--resultado", required=True, help="resultado.npz generado por ensamblador.py")
    ap.add_argument("--gt", required=True, help="ground truth .npz generado por el randomizador")
    a = ap.parse_args()
    P_hat = np.load(a.resultado)["P_hat"]
    P_gt = np.load(a.gt)["P"]
    a_pos, a_adj = metricas(P_hat, P_gt)
    print(f"A_pos = {a_pos:.4f}")
    print(f"A_adj = {a_adj:.4f}")
    print("Reconstrucción perfecta:", a_pos == 1.0)
    errores = np.argwhere(P_hat != P_gt)
    if len(errores):
        print("Celdas mal ubicadas (fila, col, 0-based):", [tuple(map(int, e)) for e in errores])


if __name__ == "__main__":
    main()
