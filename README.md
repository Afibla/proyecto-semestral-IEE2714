# Reconstrucción automática de mosaicos de parches

Proyecto semestral IEE2714 — Fundamentos de Procesamiento de Imágenes (2° 2026).

Reconstruye una imagen RGB dividida en una grilla de R×C parches permutados, con una separación
(interleave) desconocida d ∈ {0, 1, 3, 5} entre parches. Sólo requiere la imagen, R, C y el anclaje;
todo lo demás (incluido d) se estima automáticamente.

---

## 1. Instalación

Requiere Python ≥ 3.10.

```bash
pip install -r requirements.txt
```

El núcleo sólo depende de `numpy` y `pillow`. `matplotlib`, `scikit-image` y `jupyter` se usan
únicamente en el notebook de demostración.

---

## 2. Uso rápido

```bash
# 1) Generar un caso de prueba (mosaico + ground truth en archivo aparte)
python randomizador.py --imagen imagenes/1.jpg --R 8 --C 6 --d 3 --semilla 42 --mosaico caso_mosaico.png --gt caso_gt.npz
#    -> imprime un anclaje de ejemplo, p.ej.  --ancla 4 3 5 4

# 2) Ensamblar (punto de entrada principal)
python main.py --imagen caso_mosaico.png --R 8 --C 6 --ancla 4 3 5 4

# 3) Evaluar contra el ground truth (rutina externa, después del ensamblado)
python evaluacion.py --resultado salida/resultado.npz --gt caso_gt.npz
```

Uso desde Python:

```python
import numpy as np
from PIL import Image
from main import resolver

mosaico = np.array(Image.open("caso_mosaico.png").convert("RGB"))
res = resolver(mosaico, R=8, C=6, anclaje_src=(3, 2), anclaje_tgt=(4, 3))   # 0-based
res["reconstruida"], res["P_hat"], res["d"], res["tiempos"], res["diagnostico"]
```

---

## 3. Punto de entrada: `main.py`

### Entradas obligatorias

| argumento | descripción |
|---|---|
| `--imagen` | mosaico RGB de 8 bits (cualquier formato que lea Pillow) |
| `--R`, `--C` | número de filas y columnas de la grilla |
| `--ancla r_s c_s r_t c_t` | la pieza en la posición (r_s, c_s) del mosaico de entrada va en la posición (r_t, c_t) de la salida. **1-based por defecto** (1…R, 1…C) |

### Parámetros opcionales

| argumento | default | descripción |
|---|---|---|
| `--salida` | `salida/` | carpeta donde se guardan los resultados |
| `--base0` | desactivado | interpreta `--ancla` en índices 0-based |
| `--sin-ancla` | desactivado | modo sin anclaje (bonus); `--ancla` no es necesario |
| `--no-interpolar` | desactivado | no genera la imagen con franjas interpoladas |

No hay parámetros que ajustar por imagen: la configuración por defecto es la que se usa en todos los experimentos.

### Salidas (en la carpeta `--salida`)

| archivo | contenido |
|---|---|
| `reconstruida.png` | imagen reconstruida, **mismas dimensiones que el mosaico de entrada**, franjas de interleave en cero |
| `interpolada.png` | visualización continua con las franjas interpoladas (sección 4 del enunciado) |
| `P_hat.txt` | matriz P̂ (R×C) en **1-based**: cada celda contiene k = (r_s−1)·C + c_s del parche de entrada ubicado ahí |
| `resultado.npz` | `P_hat` (0-based), `P_hat_1based`, `d`, `R`, `C` |
| `diagnostico.json` | interleave estimado y chequeos, tiempos por etapa, energía final, fracción de fronteras best-buddy, candidato elegido |

### Convención de índices

- Línea de comandos y `P_hat.txt`: **1-based**.
- Todo el código interno y `resultado.npz["P_hat"]`: **0-based**, k = r_s·C + c_s, `P_hat[r, c] = k`.
- El ground truth del randomizador (`P` en el `.npz`) también es 0-based y tiene el mismo significado que `P_hat`.

---

## 4. Scripts separados

| script | función |
|---|---|
| `randomizador.py` | genera casos: crop centrado, parches, franjas de ceros, permutación con semilla. Guarda el ground truth en un `.npz` aparte. Rechaza configuraciones con parches fuera de 64–512 px o d inválido |
| `main.py` | ensamblador (punto de entrada principal) |
| `evaluacion.py` | métricas A_pos y A_adj contra el ground truth (sólo después del ensamblado) |
| `interpolacion.py` | rellena las franjas de una imagen reconstruida para visualización |
| `benchmark_ensamblaje.py` | evaluación sobre muchos casos aleatorios (R, C, d, tamaño de parche y anclaje aleatorios) |
| `Demo.ipynb` | demostración visual sobre `imagenes/` y sobre imágenes de `skimage.data` |

```bash
python interpolacion.py --imagen salida/reconstruida.png --R 8 --C 6 --d 3 --salida interpolada.png
```

---

## 5. Método (resumen)

1. **Estimación del interleave** (`estimacion_interleave.py`). Para cada d ∈ {5, 3, 1} se verifica que
   *todas* las filas y columnas donde deberían estar las franjas (según la convención q / q+1) sean
   exactamente cero en toda la imagen; se elige el mayor d que cumple, o d = 0. Exigir el patrón
   completo y periódico, y no filas negras aisladas, hace la estimación robusta a regiones negras del contenido.
2. **Extracción de parches** (`extraccion_parches.py`) usando el d estimado.
3. **Compatibilidad** (`compatibilidad.py`). Disimilitud tipo MGC (Mahalanobis Gradient Compatibility,
   Gallagher 2012): el gradiente que cruza la costura se compara con la distribución (media y covarianza
   RGB) de los gradientes del borde de cada parche, desde ambos lados. El gradiente cruzado se divide
   por d+1 para considerar los píxeles perdidos en la franja. Matrices separadas para uniones horizontales y
   verticales; todo vectorizado.
4. **Ensamblaje** (`ensamblaje.py`).
   - Normalización por segundo mejor: Dn(i,j) = D(i,j) / min(2.º mejor de i, 2.º mejor de j).
     Dn < 1 equivale a que (i, j) sean best-buddies mutuos (Pomeranz et al. 2011).
   - Colocador voraz por confianza (Paikin & Tal 2015): en cada paso se ubica el par (celda, parche) de
     menor Dn promedio con sus vecinos ya colocados, sin salir de R×C.
   - Varios candidatos: uno parte del anclaje; otros parten de las semillas más confiables en un lienzo
     libre y se trasladan para respetar el anclaje. Se elige el de menor energía.
   - Refinamiento: traslado de segmentos completos (bloques unidos por best-buddies) y búsqueda local
     por intercambio de pares con costo incremental. El anclaje queda fijo.
   - Sin anclaje: el mismo procedimiento. Como la solución debe llenar exactamente R×C, la posición
     absoluta queda determinada por los bordes de la grilla.
5. **Reconstrucción** (`reconstruccion.py`): reinserta los parches con las franjas en cero y la misma
   geometría del randomizador.
6. **Interpolación** (`interpolacion.py`): lineal en las franjas internas; en los cruces, interpolación
   separable (primero x, luego y), equivalente a bilineal entre las 4 esquinas; extensión del valor de
   borde en el marco externo.

---

## 6. Reproducir los experimentos

```bash
# Benchmark sobre las imágenes de imagenes/ (40 casos aleatorios, semilla fija)
python benchmark_ensamblaje.py --imagenes imagenes --casos 40 --semilla 1 --ph_max 400

# Sólo un modo y más casos
python benchmark_ensamblaje.py --metodos con_ancla --casos 100 --semilla 2
```

El benchmark imprime A_pos, A_adj, la tasa de reconstrucciones perfectas (A_pos = 1) y los tiempos
promedio y máximo. Todos los casos son reproducibles con la misma semilla.

Para las figuras, abrir y ejecutar `Demo.ipynb`. Los mosaicos y ground truth generados se guardan en
`resultados_demo/`.

---

## 7. Estructura

```
main.py                   punto de entrada del ensamblador
estimacion_interleave.py  estimación automática de d
extraccion_parches.py     recorte de parches
compatibilidad.py         disimilitud MGC adaptada al interleave
ensamblaje.py             colocador por confianza + refinamiento
reconstruccion.py         armado de la imagen de salida
interpolacion.py          visualización con franjas interpoladas
randomizador.py           generador de casos y ground truth
evaluacion.py             métricas A_pos / A_adj
benchmark_ensamblaje.py   experimentos masivos
Demo.ipynb                demostración visual
imagenes/                 imágenes de prueba
```

---

## Referencias

- A. C. Gallagher, "Jigsaw puzzles with pieces of unknown orientation," *CVPR*, 2012.
- D. Pomeranz, M. Shemesh, O. Ben-Shahar, "A fully automated greedy square jigsaw puzzle solver," *CVPR*, 2011.
- G. Paikin, A. Tal, "Solving multiple square jigsaw puzzles with missing pieces," *CVPR*, 2015.
