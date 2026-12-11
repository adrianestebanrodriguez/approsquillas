# OptiRosquilla Pro 2.0

Aplicación de simulación, control de calidad y diseño de formulación para rosquillas de
queso. Responde cinco preguntas de planta:

1. **¿Este lote se aprueba?** → simulador con dictamen, bandas de ficha e incertidumbre.
2. **¿Qué cambio para mejorarlo?** → optimizador inverso con prioridades y variables bloqueadas.
3. **¿Qué variable manda?** → tornado, barridos 1D y mapas 2D.
4. **¿Y si tengo 300 lotes?** → carga CSV/XLSX, validación y exportación Excel.
5. **¿Puedo defender el resultado?** → reporte HTML por lote y ficha de trazabilidad del modelo.

> **Datos sintéticos.** El dataset es un generador de proceso calibrado, reproducible y
> documentado. Sirve para desarrollo, docencia y demostración. **No sustituye validación
> experimental, microbiológica ni sensorial.**

---

## 1. Inicio rápido

Requisitos: Python 3.11+ (probado en 3.14.6) y las dependencias de `requirements.txt`.

```powershell
cd approsquillas
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/build_assets.py --force   # dataset + modelo + ficha + metadatos
streamlit run app.py
```

Abre `http://localhost:8501`. Los assets ya vienen generados; solo necesitas reconstruirlos
si cambias el generador, el modelo o quieres verificar la reproducibilidad.

### Verificación

```powershell
python -m pytest tests -q
```

25 pruebas cubren contrato de assets, dictamen, optimizador, sensibilidad, lote masivo,
reporte, renderizado de HTML, reconstrucción del modelo ante un pickle incompatible y dos
pruebas de humo que arrancan la app y procesan un lote de archivo.

### Publicar en la web

Las instrucciones completas (Streamlit Cloud, Hugging Face Spaces, Docker/Render, Podman,
VPS con HTTPS) están en [`DEPLOY.md`](DEPLOY.md). Incluye `Dockerfile`, `compose.yaml`,
unidad Quadlet (`deploy/optirosquilla.container`), `render.yaml` y `.streamlit/config.toml`.

Si tu hosting es **compartido (cPanel)**, la app no puede ejecutarse ahí; `landing/` incluye
una página de presentación lista para subir a `public_html`, con instrucciones en
[`landing/README.md`](landing/README.md).

Si el servidor instala una versión de scikit-learn distinta a la del build, la app
reconstruye el modelo en memoria con el mismo dataset y semilla (ver `DEPLOY.md` §1).

---

## 2. Pantallas

| Pantalla | Qué resuelve |
|---|---|
| **Simulador** | 10 entradas agrupadas (materias primas, formulación, horneado), presets, 4 tarjetas KPI con banda, dispersión, causas del dictamen, historial de sesión y reporte HTML. |
| **Optimizador** | Pesos 0–5 por criterio, variables bloqueadas, búsqueda evolutiva, top-5 propuestas diversas, frente de Pareto y aplicación directa al simulador. |
| **Sensibilidad** | Tornado ±10 % del dominio, barrido 1D con banda de ficha y mapa 2D con límites LSL/USL. |
| **Especificaciones** | Editor de límites, objetivos, dominios, pasos y unidades; validación, chequeo de alcanzabilidad, guardado versionado y restauración de fábrica. |
| **Lotes masivos** | Plantilla CSV, CSV/XLSX, validación por fila y columna, predicción masiva, causas de rechazo, filtro por dictamen y descarga XLSX. |
| **Modelo** | Métricas test/dominio, importancia de variables, paridad, residuales, ficha técnica, hashes y límites declarados. |

El dictamen usa siempre icono + texto + color (nunca solo color). Los estados son:

- `OK` → dentro de la banda con margen.
- `EN LÍMITE` → dentro, pero a menos del 5 % del rango de un límite.
- `FUERA` → cruza LSL o USL.
- Dictamen del lote: `APROBADO` (todo OK), `EN LÍMITE` (algún aviso) o `RECHAZADO`
  (algún criterio fuera).

---

## 3. Ficha de calidad

| Salida | Unidad | Objetivo | LSL | USL |
|---|---|---:|---:|---:|
| Volumen de expansión | cm³/g | 3,55 | 3,30 | 3,80 |
| Fracturabilidad | % | 1,85 | — | 4,00 |
| Defecto sensorial | /10 | 0,50 | — | 1,50 |
| Variabilidad de tamaño (CV) | % | 4,10 | — | 5,50 |

Entradas: acidez y poder de expansión del almidón de yuca, amilosa del maíz, humedad y carga
microbiológica del queso, ratio yuca/maíz, porcentaje de queso y de grasa, temperatura y
tiempo de horneado.

Los valores viven en `assets/specs.json`. La UI no contiene constantes de proceso: todo
límite, etiqueta, unidad y dominio se lee de ese archivo.

---

## 4. Modelo

Arquitectura **híbrida**: regresión lineal multi-salida para tendencia y extrapolación
estable + `RandomForestRegressor` sobre los residuales para curvaturas, umbrales e
interacciones. La dispersión entre árboles, sumada al residual de test, se muestra como
señal de estabilidad (no es un intervalo de confianza formal).

| Criterio | R² test | MAE test | % en spec test | R² dominio | % en spec dominio |
|---|---:|---:|---:|---:|---:|
| Expansión | 0,895 | 0,105 | 50,6 % | 0,887 | 41,1 % |
| Fracturabilidad | 0,946 | 0,170 | 97,9 % | 0,947 | 96,8 % |
| Defecto sensorial | 0,961 | 0,118 | 82,2 % | 0,963 | 77,5 % |
| CV de tamaño | 0,897 | 0,145 | 95,1 % | 0,910 | 91,5 % |

La baja proporción de expansión dentro de ficha refleja el muestreo amplio del dataset,
no un fallo del dictamen: en el vector de objetivos de la ficha el modelo predice
**3,572 / 1,891 / 0,539 / 4,178** y devuelve **APROBADO**. Esta verificación se ejecuta
automáticamente en `scripts/build_assets.py` y bloquea la construcción si falla.

- Dataset: 15 000 lotes sintéticos, semilla `20261211`, partición 80/20.
- Modelo: 5,4 MB, scikit-learn 1.9.0.
- Metadatos y hashes: `assets/metadata.json`.
- Muestra de paridad: `assets/test_sample.csv` (800 lotes).

---

## 5. Arquitectura

```text
app.py                     Entrada Streamlit + st.navigation + sidebar
core/
  config.py                Rutas, versión y disclaimer
  specs.py                 SpecSet y VariableSpec (contrato central)
  default_specs.py         Valores de fábrica
  assets.py                Carga y validación del contrato de assets
  model.py                 Modelo híbrido y dispersión
  predict.py               Predicción, estados y dictamen
  optimize.py              Diseño inverso y Pareto
  sensitivity.py           Tornado, barrido y superficie
  batch.py                 Validación y predicción masiva
  report.py                Reporte HTML autocontenido
  formatting.py            Números y metadatos visuales
ui/
  components.py            Estilos, tarjetas, banner, tablas
  state.py                 Formulación, historial y navegación
  runtime.py               Caché de assets
  pages/                   Las seis pantallas
data/generate_dataset.py   Generador sintético reproducible
scripts/build_assets.py    Dataset → modelo → specs → metadata
tests/                     Núcleo + prueba de humo de la app
assets/                    model.joblib, specs.json, metadata.json, test_sample.csv
```

**Reglas de cálculo**

- Ninguna entrada sale de `domain_min..domain_max`; no hay extrapolación silenciosa.
- Las columnas se resuelven por nombre, nunca por posición.
- El optimizador minimiza distancia ponderada al target + penalización fuerte por salir de ficha.
- Todo redondeo y unidad proviene de la ficha.
- El modelo se cachea con `st.cache_resource`.

---

## 6. Lotes masivos

1. Descarga la plantilla desde la pantalla **Lotes masivos**.
2. Rellena `lote_id` (opcional) y las 10 columnas de entrada.
3. Sube CSV (coma o punto y coma) o XLSX.
4. Revisa errores (no numéricos, columnas faltantes, fuera de dominio) y advertencias
   (fuera de LSL/USL de ficha, IDs duplicados).
5. Procesa y descarga el libro con hojas **Lotes**, **Resumen** y **Especificaciones**.

Máximo 5 000 lotes por archivo. Las filas inválidas se excluyen y se reportan; el resto se
procesa.

---

## 7. Reconstruir y versionar

```powershell
python scripts/build_assets.py --force
```

Genera de nuevo:

- `data/rosquillas_sintetico.csv`
- `assets/model.joblib`
- `assets/specs.json`
- `assets/metadata.json`
- `assets/test_sample.csv`

La construcción falla si el dictamen en el óptimo no es APROBADO o si algún R² de test baja
de 0,80. Para producción real: reemplaza el generador por datos de planta, reentrena, congela
la versión y añade autenticación y logging.

---

## 8. Riesgos cubiertos

| Riesgo original | Mitigación |
|---|---|
| Dictamen roto en el óptimo (expansión 3,824 > 3,8) | Dataset/modelo nuevos + verificación automática en la construcción |
| Límites y rangos en código | `specs.json` como fuente única + editor en la app |
| Sliders fuera de ficha | Dominios derivados de LSL/USL ±15 % y validación estricta |
| Orden de features hardcodeado | Construcción por nombre desde `SpecSet` |
| Asume exactamente 4 salidas | UI y núcleo iteran sobre `specs.outputs` |
| Semáforo sin color | Icono + texto + color + borde |
| Pickle frágil y versión de sklearn | `joblib`, metadatos, pin en `requirements.txt`, validación de contrato |
| Falsa precisión | Dispersión visible y etiquetada como señal, no intervalo formal |
| Sin lote masivo ni reportes | Módulos Lotes y Reporte HTML |
| Sin pruebas | 25 tests + humo de app y de lote masivo |
| Dataset inexistente | Generador sintético reproducible y declarado |

---

## 9. Limitaciones y siguiente paso

- El dataset es sintético: las relaciones físico-químicas son plausibles, no medidas.
- La dispersión no modela error de muestreo ni incertidumbre de laboratorio.
- El optimizador es heurístico: entrega buenas propuestas, no un óptimo matemático certificado.
- No hay autenticación, auditoría de usuarios ni integración con LIMS/ERP.

Para convertirlo en herramienta de planta: sustituir el generador por históricos reales,
validar el modelo contra lotes ciegos, congelar `specs.json` por campaña, registrar cada
predicción y añadir control de acceso.

---

## 10. Solución de problemas

- **`No se encontraron los assets`** → ejecuta `python scripts/build_assets.py --force`.
- **Error al deserializar el modelo** → reinstala la versión de scikit-learn de
  `requirements.txt` y regenera los assets (el `.joblib` está atado a la versión).
- **CSV no se lee** → usa la plantilla descargable; se aceptan coma o punto y coma y BOM UTF-8.
- **La ficha editada no aparece** → pulsa **Guardar ficha**; la caché se invalida sola.
- **Acentos raros en consola de Windows** → es la página de códigos de la terminal; los
  archivos y la app son UTF-8.
