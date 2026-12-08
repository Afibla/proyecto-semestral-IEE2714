# main.py
# PUNTO DE ENTRADA DEL ENSAMBLADOR.
# Entradas obligatorias: imagen del mosaico, R, C y el anclaje (r_s, c_s) -> (r_t, c_t).
# Todo lo demás (interleave d, parámetros del método) se determina automáticamente.
#
# CONVENCIÓN DE ÍNDICES
#   - En la línea de comandos el anclaje se entrega en 1-based (1..R, 1..C), igual
#     que en el enunciado. Con --base0 se puede entregar en 0-based.
#   - Internamente todo el código usa 0-based: k = r_s*C + c_s, P_hat[r, c] = k.
#   - Archivos de salida:
#       P_hat.txt      -> 1-based, k = (r_s-1)*C + c_s  (formato del enunciado)
#       resultado.npz  -> P_hat (0-based) y P_hat_1based, d, R, C
#
# Uso:
#   python main.py --imagen mosaico.png --R 6 --C 7 --ancla 2 3 1 4
#   python main.py --imagen mosaico.png --R 6 --C 7 --sin-ancla        (modo bonus)

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from estimacion_interleave import estimarInterleave
from extraccion_parches import extraerParches
from compatibilidad import calcular_matrices_mgc
from ensamblaje import ensamblar
from reconstruccion import reconstruir_mosaico
from interpolacion import interpolar_franjas


def resolver(mosaico, R, C, anclaje_src=None, anclaje_tgt=None):
    """
    API principal (0-based).
    mosaico: (H, W, 3) uint8.  anclaje_src/anclaje_tgt: (fila, col) 0-based, o None (sin anclaje).
    Devuelve un dict con: reconstruida (H x W x 3, mismas dimensiones que la entrada),
    P_hat (R x C, 0-based), d, tiempos y diagnóstico.
    """
    if mosaico.ndim != 3 or mosaico.shape[2] != 3:
        raise ValueError("Se espera una imagen RGB (H, W, 3)")
    H, W = mosaico.shape[:2]
    tiempos = {}

    t = time.perf_counter()
    d, diag_d = estimarInterleave(mosaico, R, C)
    tiempos["interleave_s"] = time.perf_counter() - t

    t = time.perf_counter()
    parches = extraerParches(mosaico, R, C, d)
    tiempos["extraccion_s"] = time.perf_counter() - t

    t = time.perf_counter()
    D_h, D_v = calcular_matrices_mgc(parches, d)
    tiempos["compatibilidad_s"] = time.perf_counter() - t

    t = time.perf_counter()
    P_hat, diag = ensamblar(D_h, D_v, R, C, anclaje_src, anclaje_tgt)
    tiempos["ensamblaje_s"] = time.perf_counter() - t

    t = time.perf_counter()
    reconstruida = reconstruir_mosaico(parches, P_hat, H, W, d)
    tiempos["reconstruccion_s"] = time.perf_counter() - t
    tiempos["total_s"] = sum(tiempos.values())

    return dict(reconstruida=reconstruida, P_hat=P_hat, d=d, parches=parches,
                tiempos=tiempos, diagnostico=diag,
                chequeo_interleave={str(k): bool(v) for k, v in diag_d.items()})


def main():
    ap = argparse.ArgumentParser(description="Reconstrucción automática de mosaicos de parches.")
    ap.add_argument("--imagen", required=True, help="mosaico RGB de entrada")
    ap.add_argument("--R", type=int, required=True, help="número de filas de la grilla")
    ap.add_argument("--C", type=int, required=True, help="número de columnas de la grilla")
    ap.add_argument("--ancla", type=int, nargs=4, metavar=("r_s", "c_s", "r_t", "c_t"),
                    help="anclaje: pieza (r_s, c_s) del mosaico va en (r_t, c_t). 1-based por defecto")
    ap.add_argument("--base0", action="store_true", help="el anclaje se entrega en índices 0-based")
    ap.add_argument("--sin-ancla", action="store_true", help="modo sin anclaje (bonus)")
    ap.add_argument("--salida", default="salida", help="carpeta de salida (default: salida/)")
    ap.add_argument("--no-interpolar", action="store_true", help="no generar la visualización interpolada")
    a = ap.parse_args()

    if a.ancla is None and not a.sin_ancla:
        ap.error("Debe entregar --ancla r_s c_s r_t c_t (o usar --sin-ancla)")

    mosaico = np.array(Image.open(a.imagen).convert("RGB"), dtype=np.uint8)
    R, C = a.R, a.C

    src = tgt = None
    if not a.sin_ancla:
        off = 0 if a.base0 else 1
        r_s, c_s, r_t, c_t = (v - off for v in a.ancla)
        if not (0 <= r_s < R and 0 <= c_s < C and 0 <= r_t < R and 0 <= c_t < C):
            ap.error(f"Anclaje fuera de rango para R={R}, C={C} (base {'0' if a.base0 else '1'})")
        src, tgt = (r_s, c_s), (r_t, c_t)

    res = resolver(mosaico, R, C, src, tgt)
    os.makedirs(a.salida, exist_ok=True)

    Image.fromarray(res["reconstruida"]).save(os.path.join(a.salida, "reconstruida.png"))
    if not a.no_interpolar:
        t = time.perf_counter()
        interp = interpolar_franjas(res["reconstruida"], R, C, res["d"])
        res["tiempos"]["interpolacion_s"] = time.perf_counter() - t
        Image.fromarray(interp).save(os.path.join(a.salida, "interpolada.png"))

    P_hat = res["P_hat"]
    np.savez(os.path.join(a.salida, "resultado.npz"), P_hat=P_hat, P_hat_1based=P_hat + 1,
             d=res["d"], R=R, C=C)
    np.savetxt(os.path.join(a.salida, "P_hat.txt"), P_hat + 1, fmt="%d")

    info = {
        "imagen": os.path.abspath(a.imagen),
        "R": R, "C": C,
        "dimensiones_entrada": list(mosaico.shape),
        "dimensiones_salida": list(res["reconstruida"].shape),
        "interleave_estimado": int(res["d"]),
        "chequeo_interleave": res["chequeo_interleave"],
        "anclaje_1based": None if src is None else {"src": [src[0] + 1, src[1] + 1], "tgt": [tgt[0] + 1, tgt[1] + 1]},
        "convencion_P_hat_txt": "1-based, k = (r_s-1)*C + c_s",
        "tiempos": res["tiempos"],
        "diagnostico": res["diagnostico"],
    }
    with open(os.path.join(a.salida, "diagnostico.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False, default=float)

    print(f"Interleave estimado: d = {res['d']}")
    print("P_hat (1-based, k = (r_s-1)*C + c_s):")
    print(P_hat + 1)
    print("Tiempos [s]:", {k: round(v, 3) for k, v in res["tiempos"].items()})
    print(f"Fracción de fronteras best-buddy (confianza): {res['diagnostico']['fraccion_bb']:.3f}")
    print("Resultados guardados en:", os.path.abspath(a.salida))


if __name__ == "__main__":
    main()
