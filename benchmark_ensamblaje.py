# benchmark_ensamblaje.py
# Compara métodos de compatibilidad + ensamblaje sobre casos aleatorios
# generados con randomizador.generarCaso. El ground truth se usa SÓLO
# después del ensamblado, para calcular A_pos y A_adj.
#
# Uso:
#   python benchmark_ensamblaje.py --imagenes imagenes --casos 40 --semilla 0
#   python benchmark_ensamblaje.py --metodos con_ancla sin_ancla --casos 100

import argparse
import glob
import os
import tempfile
import time

import numpy as np
from PIL import Image

from randomizador import generarCaso
from estimacion_interleave import estimarInterleave
from extraccion_parches import extraerParches
from evaluacion import metricas   # métricas de la sección 5 (A_pos, A_adj)


# ---------------------------------------------------------------------------
# Métodos a comparar: cada uno recibe (parches, d, R, C, src, tgt) -> P_hat
# ---------------------------------------------------------------------------

def _costos_mgc(parches, d):
    import compatibilidad
    return compatibilidad.calcular_matrices_mgc(parches, d)


def _con_ancla(Dh, Dv, R, C, src, tgt):
    import ensamblaje
    return ensamblaje.ensamblar(Dh, Dv, R, C, src, tgt)[0]


def _sin_ancla(Dh, Dv, R, C, src, tgt):
    import ensamblaje
    return ensamblaje.ensamblar(Dh, Dv, R, C, None, None)[0]


METODOS = {
    # nombre: (función de costos, función de ensamblaje)
    "con_ancla": (_costos_mgc, _con_ancla),
    "sin_ancla": (_costos_mgc, _sin_ancla),
}


# ---------------------------------------------------------------------------
# Generación de casos
# ---------------------------------------------------------------------------

def generar_casos(rutas, n, rng, carpeta, ph_max=300):
    casos = []
    while len(casos) < n:
        ruta = rutas[rng.integers(len(rutas))]
        R, C = int(rng.integers(4, 10)), int(rng.integers(4, 10))
        d = int(rng.choice([0, 1, 3, 5]))
        img = Image.open(ruta).convert("RGB")
        W0, H0 = img.size
        # Tamaño de parche aleatorio dentro de [64, ph_max], respetando la proporción
        ph = int(rng.integers(64, ph_max + 1))
        pw = int(round(ph * (W0 / C) / (H0 / R)))
        if not 64 <= pw <= 512:
            continue
        img = img.resize((C * (pw + d), R * (ph + d)), Image.LANCZOS)
        i = len(casos)
        ruta_img = os.path.join(carpeta, f"img_{i}.png")
        img.save(ruta_img)
        semilla = int(rng.integers(1_000_000))
        mosaico, P_gt, _ = generarCaso(ruta_img, R, C, d, semilla,
                                       os.path.join(carpeta, f"mosaico_{i}.png"),
                                       os.path.join(carpeta, f"gt_{i}.npz"))
        # Anclaje arbitrario (no necesariamente esquina ni borde)
        r_t, c_t = int(rng.integers(R)), int(rng.integers(C))
        k = int(P_gt[r_t, c_t])
        casos.append(dict(img=os.path.basename(ruta), R=R, C=C, d=d, ph=ph, pw=pw,
                          mosaico=mosaico, P_gt=P_gt,
                          src=(k // C, k % C), tgt=(r_t, c_t)))
    return casos


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagenes", nargs="+", default=["imagenes"])
    ap.add_argument("--casos", type=int, default=30)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--ph_max", type=int, default=300)
    ap.add_argument("--metodos", nargs="+", default=list(METODOS))
    args = ap.parse_args()

    rutas = []
    for c in args.imagenes:
        rutas += sorted(glob.glob(os.path.join(c, "*.jpg")) + glob.glob(os.path.join(c, "*.png")))
    rng = np.random.default_rng(args.semilla)

    with tempfile.TemporaryDirectory() as tmp:
        casos = generar_casos(rutas, args.casos, rng, tmp, args.ph_max)

    res = {m: [] for m in args.metodos}
    cache_costos = {}
    for i, cs in enumerate(casos):
        R, C = cs["R"], cs["C"]
        d_est, _ = estimarInterleave(cs["mosaico"], R, C)
        parches = extraerParches(cs["mosaico"], R, C, d_est)
        linea = f"[{i:3d}] {cs['img']:>10s} R={R} C={C} d={cs['d']} parche={cs['ph']}x{cs['pw']}"
        for m in args.metodos:
            f_costos, f_ens = METODOS[m]
            t0 = time.perf_counter()
            clave = (f_costos.__name__, i)
            if clave not in cache_costos:
                cache_costos[clave] = (f_costos(parches, d_est), time.perf_counter() - t0)
            (Dh, Dv), t_costos = cache_costos[clave]
            t1 = time.perf_counter()
            P_hat = f_ens(Dh, Dv, R, C, cs["src"], cs["tgt"])
            t_ens = time.perf_counter() - t1
            a_pos, a_adj = metricas(P_hat, cs["P_gt"])
            res[m].append((a_pos, a_adj, t_costos, t_ens, d_est == cs["d"]))
            linea += f" | {m}: {a_pos:.2f}/{a_adj:.2f}"
        print(linea, flush=True)

    print("\nRESUMEN (promedios sobre", len(casos), "casos)")
    print(f"{'método':>18s} {'A_pos':>6s} {'A_adj':>6s} {'%perfecto':>9s} {'t_costos':>9s} {'t_ensamb':>9s} {'t_ens_max':>9s}")
    for m, v in res.items():
        v = np.array(v, dtype=float)
        print(f"{m:>18s} {v[:,0].mean():6.3f} {v[:,1].mean():6.3f} {100*np.mean(v[:,0]==1):8.1f}% "
              f"{v[:,2].mean():8.2f}s {v[:,3].mean():8.2f}s {v[:,3].max():8.2f}s")


if __name__ == "__main__":
    main()
