# ensamblaje.py
# Ensamblador global de parches a partir de matrices de disimilitud.
#
# CONVENCIÓN DE ÍNDICES (todo 0-based en código):
#   - Parche k de la grilla de ENTRADA (mosaico desordenado): k = r_s * C + c_s.
#   - P_hat[r, c] = k  ->  el parche k de la entrada va en la celda (r, c) de la salida.
#   - anclaje_src = (r_s, c_s), anclaje_tgt = (r_t, c_t), ambos 0-based.
#   - D_horiz[i, j]: costo de i a la IZQUIERDA de j.  D_vert[i, j]: i ARRIBA de j.
#
# MÉTODO (resumen):
#   1. Normalización por "segundo mejor": Dn = D / min(2do mejor de i, 2do mejor de j).
#      Dn < 1  <=>  (i, j) son best-buddies mutuos. Mide confianza, no sólo costo.
#   2. Colocador voraz por confianza: en cada paso se ubica el par (celda, parche)
#      con menor Dn promedio respecto de sus vecinos ya colocados, respetando
#      que el conjunto colocado quepa en R x C.
#   3. Varias soluciones candidatas: (a) partiendo del anclaje; (b) partiendo de
#      las semillas más confiables en un lienzo libre y luego trasladando para que
#      el anclaje quede en su lugar. Se elige la de menor energía.
#   4. Refinamiento: (a) re-ubicación de segmentos (bloques conectados por
#      best-buddies se trasladan completos y se recoloca el resto);
#      (b) intercambios de pares con costo incremental (sólo fronteras afectadas).
#   El anclaje queda fijo durante todo el proceso. Sin anclaje (anclaje_src=None)
#   el método es el mismo, sin restricción de posición (modo bonus).

import time
import numpy as np


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
# Encuentra el segundo menor de cada fila/columna de una matriz.
def _segundo_menor(M, axis):
    return np.partition(M, 1, axis=axis).take(1, axis=axis)


def normalizar_disimilitud(D):
    """Dn[i, j] = D[i, j] / min(2do menor de la fila i, 2do menor de la columna j)."""
    D = np.array(D, dtype=np.float64, copy=True)
    np.fill_diagonal(D, np.inf)
    finitos = D[np.isfinite(D)]
    eps = 1e-9 + 1e-6 * (np.median(finitos) if finitos.size else 1.0)
    s_fila = _segundo_menor(D, 1)
    s_col = _segundo_menor(D, 0)
    den = np.minimum(s_fila[:, None], s_col[None, :]) + eps
    Dn = D / den
    np.fill_diagonal(Dn, np.inf)
    return Dn


def best_buddies(D):
    """BB[i, j] = True si j es el mejor vecino de i y viceversa."""
    D = np.array(D, dtype=np.float64, copy=True)
    np.fill_diagonal(D, np.inf)
    N = D.shape[0]
    mejor_fila = np.argmin(D, axis=1)
    mejor_col = np.argmin(D, axis=0)
    BB = np.zeros((N, N), dtype=bool)
    i = np.arange(N)
    ok = mejor_col[mejor_fila] == i
    BB[i[ok], mejor_fila[ok]] = True
    return BB


def energia(grid, M_h, M_v):
    """Suma de costos de todas las fronteras internas de la grilla completa."""
    return float(M_h[grid[:, :-1], grid[:, 1:]].sum() + M_v[grid[:-1, :], grid[1:, :]].sum())


def fraccion_best_buddies(grid, BB_h, BB_v):
    """Fracción de fronteras de la solución que son best-buddies (diagnóstico sin GT)."""
    n = BB_h[grid[:, :-1], grid[:, 1:]].sum() + BB_v[grid[:-1, :], grid[1:, :]].sum()
    R, C = grid.shape
    return float(n) / (R * (C - 1) + (R - 1) * C)


# ---------------------------------------------------------------------------
# Colocador voraz por confianza
# ---------------------------------------------------------------------------

def _colocar(Dn_h, Dn_v, alto, ancho, iniciales, lim_R, lim_C):
    """
    Llena un lienzo alto x ancho partiendo de 'iniciales' {(r, c): k} hasta
    ubicar los N parches. El conjunto colocado debe caber en un rectángulo
    lim_R x lim_C. Devuelve el lienzo con -1 en celdas vacías.
    """
    N = Dn_h.shape[0]
    grid = -np.ones((alto, ancho), dtype=int)
    libre = np.ones(N, dtype=bool)
    for (r, c), k in iniciales.items():
        grid[r, c] = k
        libre[k] = False

    ocup = grid >= 0 # True en celdas ocupadas
    rs, cs = np.nonzero(ocup)
    rmin, rmax, cmin, cmax = rs.min(), rs.max(), cs.min(), cs.max()

    INF = np.inf
    while libre.any():
        # Celdas vacías con al menos un vecino ocupado
        vec = np.zeros_like(ocup)
        vec[1:, :] |= ocup[:-1, :] # vecino arriba?
        vec[:-1, :] |= ocup[1:, :] # vecino abajo?
        vec[:, 1:] |= ocup[:, :-1] # vecino a la izquierda?
        vec[:, :-1] |= ocup[:, 1:] # vecino a la derecha?
        frontera = vec & ~ocup     # celdas vacías con al menos un vecino ocupado

        # Evaluar cada casilla de la frontera: costo promedio de poner cada parche libre allí
        mejor_val, mejor_rc, mejor_k = INF, None, -1
        for r, c in zip(*np.nonzero(frontera)):
            # Restricción de tamaño: el rectángulo envolvente no puede superar lim_R x lim_C
            if max(rmax, r) - min(rmin, r) + 1 > lim_R or max(cmax, c) - min(cmin, c) + 1 > lim_C:
                continue
            acc = np.zeros(N)
            n = 0
            if r > 0 and grid[r - 1, c] >= 0:
                acc += Dn_v[grid[r - 1, c], :]; n += 1 # vecino arriba
            if r < alto - 1 and grid[r + 1, c] >= 0:
                acc += Dn_v[:, grid[r + 1, c]]; n += 1 # vecino abajo
            if c > 0 and grid[r, c - 1] >= 0:
                acc += Dn_h[grid[r, c - 1], :]; n += 1 # vecino izquierda
            if c < ancho - 1 and grid[r, c + 1] >= 0:
                acc += Dn_h[:, grid[r, c + 1]]; n += 1 # vecino derecha
            acc /= n
            acc[~libre] = INF
            k = int(np.argmin(acc))
            # Las celdas con más vecinos dan decisiones más confiables
            val = acc[k] / np.sqrt(n)
            if val < mejor_val:
                mejor_val, mejor_rc, mejor_k = val, (r, c), k

        if mejor_rc is None:
            raise RuntimeError("No se pudo completar el ensamblaje")
        r, c = mejor_rc
        grid[r, c] = mejor_k
        ocup[r, c] = True
        libre[mejor_k] = False
        rmin, rmax = min(rmin, r), max(rmax, r)
        cmin, cmax = min(cmin, c), max(cmax, c)
    return grid


def _recortar(lienzo, R, C):
    """Recorta el lienzo a R x C, manteniendo la parte ocupada."""
    rs, cs = np.nonzero(lienzo >= 0)
    g = lienzo[rs.min():rs.min() + R, cs.min():cs.min() + C]
    assert g.shape == (R, C) and (g >= 0).all()
    return g.copy()


def _colocar_libre(Dn_h, Dn_v, R, C, semilla):
    """Colocador sin posición absoluta: lienzo (2R-1) x (2C-1), semilla al centro."""
    lienzo = _colocar(Dn_h, Dn_v, 2 * R - 1, 2 * C - 1, {(R - 1, C - 1): semilla}, R, C)
    return _recortar(lienzo, R, C)


def _semillas(Dn_h, Dn_v, k):
    """Parches con más vecinos best-buddy y mejor confianza (candidatos a semilla)."""
    N = Dn_h.shape[0]
    mins = np.stack([Dn_h.min(axis=1), Dn_h.min(axis=0), Dn_v.min(axis=1), Dn_v.min(axis=0)])
    n_bb = (mins < 1).sum(axis=0)
    puntaje = n_bb - 1e-3 * np.minimum(mins, 10).sum(axis=0)
    return list(np.argsort(-puntaje)[:min(k, N)])


# ---------------------------------------------------------------------------
# Refinamiento
# ---------------------------------------------------------------------------

def _segmentos(grid, Dn_h, Dn_v, umbral=1.0):
    """Componentes conexas de la grilla unidas por fronteras confiables (Dn < umbral)."""
    R, C = grid.shape
    padre = list(range(R * C))

    def raiz(a):
        while padre[a] != a:
            padre[a] = padre[padre[a]]
            a = padre[a]
        return a

    for r in range(R):
        for c in range(C):
            if c + 1 < C and Dn_h[grid[r, c], grid[r, c + 1]] < umbral:
                padre[raiz(r * C + c)] = raiz(r * C + c + 1)
            if r + 1 < R and Dn_v[grid[r, c], grid[r + 1, c]] < umbral:
                padre[raiz(r * C + c)] = raiz((r + 1) * C + c)
    grupos = {}
    for a in range(R * C):
        grupos.setdefault(raiz(a), []).append(divmod(a, C))
    return sorted(grupos.values(), key=len, reverse=True)


def refinar_segmentos(grid, Dn_h, Dn_v, M_h, M_v, celda_fija=None,
                      max_iter=4, n_segmentos=2, t_max=None):
    """
    Toma los segmentos más grandes de la solución, prueba trasladarlos
    completos a otra posición (manteniendo el anclaje) y recoloca el resto
    con el colocador voraz. Acepta si baja la energía.
    """
    R, C = grid.shape
    t0 = time.perf_counter()
    mejor = grid.copy()
    e_mejor = energia(mejor, M_h, M_v)
    for _ in range(max_iter):
        mejoro = False
        segs = [s for s in _segmentos(mejor, Dn_h, Dn_v) if len(s) >= 2][:n_segmentos]
        for seg in segs:
            rs = np.array([p[0] for p in seg]); cs = np.array([p[1] for p in seg])
            ids = [mejor[p] for p in seg]
            contiene_ancla = celda_fija is not None and celda_fija in seg
            if contiene_ancla:
                desplaz = [(0, 0)]
            else:
                desplaz = [(dr, dc)
                           for dr in range(-rs.min(), R - rs.max())
                           for dc in range(-cs.min(), C - cs.max())]
            for dr, dc in desplaz:
                ini = {(r + dr, c + dc): k for r, c, k in zip(rs, cs, ids)}
                if celda_fija is not None:
                    k_a = mejor[celda_fija]
                    if celda_fija in ini and ini[celda_fija] != k_a:
                        continue
                    ini[celda_fija] = k_a
                cand = _colocar(Dn_h, Dn_v, R, C, ini, R, C)
                e = energia(cand, M_h, M_v)
                if e < e_mejor - 1e-9:
                    mejor, e_mejor, mejoro = cand, e, True
                if t_max is not None and time.perf_counter() - t0 > t_max:
                    return mejor
            if mejoro:
                break
        if not mejoro:
            break
    return mejor


def refinar_swaps(grid, M_h, M_v, celda_fija=None, max_pasadas=20):
    """
    Búsqueda local 2-opt: intercambia pares de parches si baja la energía.
    El cambio de energía se calcula sólo sobre las fronteras afectadas.
    """
    R, C = grid.shape
    g = grid.copy()
    pos = [(r, c) for r in range(R) for c in range(C) if (r, c) != celda_fija]

    def aristas(p):
        r, c = p
        a = []
        if c > 0: a.append(("h", r, c - 1))
        if c < C - 1: a.append(("h", r, c))
        if r > 0: a.append(("v", r - 1, c))
        if r < R - 1: a.append(("v", r, c))
        return a

    ar = {p: aristas(p) for p in pos}

    def costo(conj):
        s = 0.0
        for t, r, c in conj:
            s += M_h[g[r, c], g[r, c + 1]] if t == "h" else M_v[g[r, c], g[r + 1, c]]
        return s

    for _ in range(max_pasadas):
        mejoro = False
        for a in range(len(pos)):
            for b in range(a + 1, len(pos)):
                p, q = pos[a], pos[b]
                conj = set(ar[p]) | set(ar[q])
                antes = costo(conj)
                g[p], g[q] = g[q], g[p]
                if costo(conj) < antes - 1e-9:
                    mejoro = True
                else:
                    g[p], g[q] = g[q], g[p]
        if not mejoro:
            break
    return g


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

def ensamblar(D_horiz, D_vert, R, C, anclaje_src=None, anclaje_tgt=None,
              n_semillas=5, refinar=True, energia_con="Dn"):
    """
    Devuelve (P_hat, diagnostico).
    Si anclaje_src/anclaje_tgt son None se usa el modo sin anclaje.
    energia_con: "Dn" (disimilitud normalizada, recomendado) o "D" (cruda).
    """
    t0 = time.perf_counter()
    N = R * C
    if D_horiz.shape != (N, N) or D_vert.shape != (N, N):
        raise ValueError("Las matrices deben tener dimensiones N x N")

    con_ancla = anclaje_src is not None and anclaje_tgt is not None
    if con_ancla:
        r_s, c_s = anclaje_src
        r_t, c_t = anclaje_tgt
        if not (0 <= r_s < R and 0 <= c_s < C and 0 <= r_t < R and 0 <= c_t < C):
            raise ValueError("Anclaje inválido")
        k_ancla = r_s * C + c_s
        celda_fija = (r_t, c_t)
    else:
        k_ancla, celda_fija = None, None

    # convierte costos a matrices de confianza (Dn < 1 => best-buddies)
    Dn_h = normalizar_disimilitud(D_horiz)
    Dn_v = normalizar_disimilitud(D_vert)
    if energia_con == "Dn":
        # Se satura para que una sola frontera muy mala no domine la energía
        M_h, M_v = np.minimum(Dn_h, 5.0), np.minimum(Dn_v, 5.0)
    else:
        M_h = np.array(D_horiz, float) / np.median(D_horiz[np.isfinite(D_horiz)])
        M_v = np.array(D_vert, float) / np.median(D_vert[np.isfinite(D_vert)])
    BB_h, BB_v = best_buddies(D_horiz), best_buddies(D_vert) # parejas mejores amigas

    # --- 1. Candidatos ---
    candidatos = []
    if con_ancla:
        g = _colocar(Dn_h, Dn_v, R, C, {celda_fija: k_ancla}, R, C)
        candidatos.append(("ancla", g))
    semillas = _semillas(Dn_h, Dn_v, n_semillas)
    if con_ancla and k_ancla not in semillas:
        semillas.append(k_ancla)
    # elige las semillas más confiables y prueba a colocarlas en el lienzo libre
    for s in semillas:
        g = _colocar_libre(Dn_h, Dn_v, R, C, s)
        if con_ancla and g[celda_fija] != k_ancla:
            continue  # inconsistente con el anclaje
        candidatos.append((f"semilla_{s}", g))

    # calcula energía de cada candidato y elige el mejor
    energias = [energia(g, M_h, M_v) for _, g in candidatos]
    i_best = int(np.argmin(energias))
    nombre, grid = candidatos[i_best]
    t1 = time.perf_counter()

    # --- 2. Refinamiento ---
    e_ini = energias[i_best]
    if refinar:
        grid = refinar_segmentos(grid, Dn_h, Dn_v, M_h, M_v, celda_fija, t_max=10.0)
        grid = refinar_swaps(grid, M_h, M_v, celda_fija)
    t2 = time.perf_counter()

    if con_ancla:
        assert grid[celda_fija] == k_ancla
    assert len(np.unique(grid)) == N

    diag = {
        "candidato_elegido": nombre,
        "n_candidatos": len(candidatos),
        "energia_inicial": e_ini,
        "energia_final": energia(grid, M_h, M_v),
        "fraccion_bb": fraccion_best_buddies(grid, BB_h, BB_v),
        "t_colocacion_s": t1 - t0,
        "t_refinamiento_s": t2 - t1,
    }
    return grid, diag
