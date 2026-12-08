# interpolacion.py
# Visualización continua de la reconstrucción: rellena las franjas de interleave.
#
# - Franjas internas: interpolación LINEAL entre el último píxel del parche de un
#   lado y el primero del parche del otro lado (en x para franjas verticales,
#   en y para franjas horizontales).
# - Cruces entre franjas: se interpola primero en x (sólo filas de parche) y luego
#   en y sobre TODAS las columnas; como la interpolación es separable, en los
#   cruces el resultado es exactamente la interpolación BILINEAL de los 4 píxeles
#   de esquina de los parches vecinos.
# - Borde externo: extensión del valor de borde (replicación del píxel más cercano
#   del parche), que es la convención documentada.
# Uso:
#   python interpolacion.py --imagen salida/reconstruida.png --R 6 --C 7 --d 3 --salida salida/interpolada.png

import argparse

import numpy as np
from PIL import Image


def _rangos_parches(n, s, p, q):
    """Inicio y fin (exclusivo) de cada parche a lo largo de un eje."""
    return [(i * s + q, i * s + q + p) for i in range(n)]


def _interpolar_eje(img, rangos, idx_validos, eje):
    """
    Rellena a lo largo de 'eje' (1 = x, 0 = y) los huecos entre parches,
    sólo en las posiciones 'idx_validos' del otro eje.
    """
    out = img
    L = img.shape[eje]
    # Huecos internos: interpolación lineal
    for (_, fin_a), (ini_b, _) in zip(rangos[:-1], rangos[1:]):
        a, b = fin_a - 1, ini_b          # último píxel del parche A, primero del B
        for x in range(fin_a, ini_b):
            t = (x - a) / (b - a)
            if eje == 1:
                out[idx_validos, x] = (1 - t) * img[idx_validos, a] + t * img[idx_validos, b]
            else:
                out[x, idx_validos] = (1 - t) * img[a, idx_validos] + t * img[b, idx_validos]
    # Borde externo: replicación
    ini0, finN = rangos[0][0], rangos[-1][1]
    for x in range(0, ini0):
        if eje == 1: out[idx_validos, x] = img[idx_validos, ini0]
        else:        out[x, idx_validos] = img[ini0, idx_validos]
    for x in range(finN, L):
        if eje == 1: out[idx_validos, x] = img[idx_validos, finN - 1]
        else:        out[x, idx_validos] = img[finN - 1, idx_validos]
    return out


def interpolar_franjas(imagen, R, C, d):
    """
    imagen: (H, W, 3) reconstrucción con franjas en cero (mismas dims del mosaico).
    Devuelve una imagen uint8 del mismo tamaño con las franjas interpoladas.
    """
    if d == 0:
        return imagen.copy()
    H, W = imagen.shape[:2]
    sh, sw = H // R, W // C   # tamaño de cada parche
    ph, pw = sh - d, sw - d   # tamaño de la franja (dentro del parche)
    q = d // 2                # desplazamiento de la franja dentro del parche
    filas = _rangos_parches(R, sh, ph, q)
    cols = _rangos_parches(C, sw, pw, q)

    img = imagen.astype(np.float64)
    filas_parche = np.concatenate([np.arange(a, b) for a, b in filas])
    todas_cols = np.arange(W)
    img = _interpolar_eje(img, cols, filas_parche, eje=1)   # 1) en x, filas de parche
    img = _interpolar_eje(img, filas, todas_cols, eje=0)    # 2) en y, todas las columnas
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="Interpola las franjas de interleave para visualización.")
    ap.add_argument("--imagen", required=True)
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--C", type=int, required=True)
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    img = np.array(Image.open(a.imagen).convert("RGB"))
    Image.fromarray(interpolar_franjas(img, a.R, a.C, a.d)).save(a.salida)
    print("Guardado:", a.salida)


if __name__ == "__main__":
    main()
