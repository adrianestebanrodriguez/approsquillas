# PLAN — OptiRosquilla Pro 2.0

> Producto completo de simulación, control de calidad y diseño de formulación para rosquillas de queso.
> Fecha: 2026-12-11 · Estado: implementado y verificado (25 tests)

---

## 1. Objetivo

Convertir el simulador de una sola pantalla en una herramienta de planta que responde tres preguntas:

1. **¿Este lote se aprueba?** → Simulador con dictamen, bandas de especificación e incertidumbre.
2. **¿Qué cambio para mejorarlo?** → Optimizador inverso y análisis de sensibilidad.
3. **¿Qué variable manda?** → Importancia de variables, tornado y mapas 2D.
4. **¿Y si tengo 200 lotes?** → Carga masiva CSV, validación y exportación XLSX.
5. **¿Puedo defender el resultado?** → Reporte HTML por lote, trazabilidad de modelo y versión.

**Usuarios:** jefe de calidad, operador de planta, I+D y docencia.

---

## 2. Alcance del producto

| Módulo | Entregable |
|---|---|
| Simulador | Entradas desde especificaciones, presets, 4 KPIs con banda, incertidumbre, dictamen y reporte |
| Optimizador | Diseño inverso con prioridades, variables bloqueadas, top-5 candidatos y frente de Pareto |
| Sensibilidad | Tornado ±10 %, barridos 1D y mapas de calor 2D con zona aprobada |
| Especificaciones | Editor LSL/target/USL de entradas y salidas, validación, guardado y restauración |
| Lotes | Plantilla CSV, validación, predicción masiva, resumen y descarga XLSX |
| Modelo | Métricas, importancia, paridad, residuales, versión y disclaimer |
| Núcleo | Assets versionados, predicción con incertidumbre, optimizador, sensibilidad, reportes, tests |

---

## 3. Dataset sintético (decisión de diseño)

No existe dataset, métricas ni rangos de entrenamiento en el `.pkl` original. Para poder
entregar un producto verificable se construye un **dataset sintético calibrado** con un
generador de proceso documentado y reproducible.

### 3.1 Por qué sintético

- El modelo original no es auditable: no hay datos, métricas ni semilla.
- El modelo original falla en su propio óptimo (expansión 3,824 > USL 3,8).
- Se necesita un dominio de entrenamiento conocido para impedir extrapolaciones.

### 3.2 Generador

`data/generate_dataset.py` implementa un modelo de proceso con:

- 10 variables de entrada muestreadas en su **dominio de entrenamiento**
  (LSL/USL ± 15 % del rango), más una componente concentrada alrededor del target
  para resolver la zona de interés.
- 4 salidas con respuesta física plausible y **acoplamientos reales**:
  - expansión: sube con poder de expansión y ratio de yuca; baja con amilosa, queso y
    exceso de grasa; óptimo térmico (temperatura y tiempo).
  - fracturabilidad: sube con amilosa, temperatura y tiempo; baja con grasa y poder.
  - defecto sensorial: sube con carga microbiológica, humedad, tiempo y acidez extrema.
  - CV de tamaño: sube con desviación de temperatura y ratio de yuca; baja con tiempo.
- Ruido gaussiano por salida y recorte a rangos físicos.
- Semilla fija (`20261211`), 15 000 lotes, partición 80/20.

El dataset resultante se guarda en `data/rosquillas_sintetico.csv` y el modelo en
`assets/model.joblib`. Todo el pipeline se regenera con:

```bash
python scripts/build_assets.py
```

### 3.3 Calibración

Tras entrenar, se evalúa el modelo en el vector de targets de la ficha. Las
especificaciones de salida se fijan de modo que **el óptimo recomendado cumpla**
(objetivo: expansión dentro de 3,30–3,80, fracturabilidad ≤ 4 %, defecto ≤ 1,5,
CV ≤ 5,5 %). Las métricas R², MAE y cumplimiento en test se guardan en
`assets/metadata.json` y se muestran en la pantalla *Modelo*.

### 3.4 Limitación declarada

El dataset es sintético y sirve para desarrollo, docencia y demostración. **No sustituye
validación experimental, microbiológica ni sensorial.** La app lo declara en la interfaz,
el README y el reporte.

---

## 4. Arquitectura

```text
approsquillas/
├─ app.py                      # entrada Streamlit + navegación + estado global
├─ PLAN.md                     # este documento
├─ README.md                   # operación y despliegue
├─ requirements.txt
├─ assets/
│  ├─ model.joblib             # modelo híbrido (lineal + RandomForest) sklearn 1.9
│  ├─ specs.json               # fuente única de verdad (entrada y salida)
│  ├─ metadata.json            # versión, métricas, rangos, semilla, importancias
│  └─ test_sample.csv          # muestra de test para paridad/residuales
├─ core/
│  ├─ config.py                # rutas y constantes
│  ├─ assets.py                # carga cacheada + validación de esquema + hash
│  ├─ specs.py                 # SpecSet, validación y guardado
│  ├─ model.py                 # modelo híbrido y dispersión entre árboles
│  ├─ predict.py               # predicción, incertidumbre, dictamen
│  ├─ optimize.py              # diseño inverso + Pareto
│  ├─ sensitivity.py           # tornado, barridos y superficies
│  ├─ batch.py                 # validación y predicción masiva
│  ├─ report.py                # reporte HTML autocontenido
│  └─ formatting.py            # etiquetas, unidades y formato numérico
├─ ui/
│  ├─ components.py            # tarjetas, banner, medidores, estilo
│  ├─ state.py                 # formulación activa, historial y navegación
│  ├─ runtime.py               # caché de assets y muestra de test
│  └─ pages/
│     ├─ simulador.py
│     ├─ optimizador.py
│     ├─ sensibilidad.py
│     ├─ especificaciones.py
│     ├─ lotes.py
│     └─ modelo.py
├─ data/
│  ├─ generate_dataset.py
│  └─ rosquillas_sintetico.csv
├─ scripts/
│  └─ build_assets.py
└─ tests/
   └─ test_core.py
```

**Principio:** la UI no contiene constantes de proceso. Todo límite, unidad, etiqueta y
rango vive en `assets/specs.json` o `assets/metadata.json`.

---

## 5. Contrato de datos

### 5.1 `specs.json`

```json
{
  "version": "2.0.0",
  "updated_at": "2026-12-11",
  "inputs": [
    {
      "key": "acidez_almidon_yuca",
      "label": "Acidez del almidón de yuca",
      "unit": "meq NaOH/100 g",
      "group": "Materias primas",
      "target": 3.98, "lsl": 2.88, "usl": 4.93,
      "domain_min": 2.57, "domain_max": 5.24,
      "step": 0.01, "decimals": 2, "help": "..."
    }
  ],
  "outputs": [
    {
      "key": "expansion_cm3_g",
      "label": "Volumen de expansión",
      "unit": "cm³/g",
      "target": 3.55, "lsl": 3.30, "usl": 3.80,
      "decimals": 2, "lower_is_better": false,
      "help": "..."
    }
  ]
}
```

Las salidas con solo límite superior usan `lsl: null`.

### 5.2 `metadata.json`

Incluye `model_version`, `trained_at`, `sklearn_version`, `n_samples`, `seed`,
`dataset_hash`, `metrics` (R², MAE, RMSE y % dentro de spec por salida),
`feature_importances`, `input_ranges` y `predicted_at_target`.

### 5.3 Predicción

`core.predict.predict_formulation(values) -> PredictionResult`

- `values`: dict `{feature: float}`; el orden se resuelve por nombre, nunca por posición.
- Devuelve por salida: `value`, `sd` (dispersión entre árboles), `status`
  (`ok` / `warn` / `out`), `margin` y `distance_to_target`.
- `verdict`: `APROBADO` / `EN LÍMITE` / `RECHAZADO` con lista de causas.

Regla de estado:

- `out` si el valor sale de `[LSL, USL]`.
- `warn` si está dentro pero a menos del 5 % del rango de un límite.
- `ok` en el resto.

---

## 6. Pantallas

### 6.1 Simulador

- Panel izquierdo con grupos: Materias primas · Formulación · Horneado.
- Sliders con rango `domain_min..domain_max`, paso por variable y ayuda con LSL/USL.
- Presets: Óptimo de ficha, Último lote de la sesión, LSL, USL y Aleatorio.
- Banner de dictamen (icono + texto + color, nunca solo color).
- Cuatro tarjetas: valor, unidad, banda objetivo, posición dentro de la banda y
  dispersión entre árboles.
- Panel “¿Por qué?” con distancia al target y las 3 variables que más influyen.
- Botones: guardar lote en historial de sesión y descargar reporte HTML.

### 6.2 Optimizador

- Pesos por salida (0–5) para definir prioridades.
- Variables bloqueadas con su valor actual.
- Ejecuta búsqueda global (evolución diferencial + muestreo) y devuelve top-5
  formulaciones con predicción, distancia y cumplimiento.
- Gráfico de Pareto expansión vs CV (o el par que elija el usuario) con el lote actual.
- Botón “Aplicar al simulador”.

### 6.3 Sensibilidad

- Tornado: efecto de ±10 % del dominio en cada entrada sobre la salida elegida.
- Barrido 1D: curva de la salida, banda LSL/USL y punto actual.
- Mapa 2D: superficie de la salida para dos variables, contorno de zona aprobada.

### 6.4 Especificaciones

- `st.data_editor` con entradas y salidas.
- Validación: `LSL < target < USL`, dominio dentro de rangos físicos.
- Guardar en `assets/specs.json`, descargar JSON y restaurar de fábrica.
- Aviso si algún target de salida no es alcanzable por el modelo.

### 6.5 Lotes

- Descarga de plantilla CSV con las 10 columnas.
- Carga de CSV, validación de columnas, tipos, NaN y dominio.
- Predicción masiva, resumen por estado y causas de rechazo.
- Descarga XLSX con predicciones, estados e incertidumbre.

### 6.6 Modelo

- Métricas de test por salida y % dentro de especificación.
- Importancia de variables.
- Paridad predicho vs real y residuales desde `test_sample.csv`.
- Ficha técnica del modelo: versión, fecha, semilla, hash del dataset, sklearn.
- Disclaimer visible.

---

## 7. Reglas de cálculo

1. **Sin extrapolación silenciosa:** toda entrada se valida contra `domain_min/max`.
2. **Feature order:** dict por nombre → `DataFrame(columns=features)`.
3. **Salidas genéricas:** el wrapper devuelve dict; agregar o quitar salidas no rompe la UI.
4. **Incertidumbre:** desviación entre los árboles del bosque; se muestra como ±1 sd y
   se etiqueta como dispersión del modelo, no intervalo de confianza formal.
5. **Optimizador:** objetivo = suma ponderada de distancias normalizadas al target +
   penalización fuerte por salir de LSL/USL; semilla fija; top-N deduplicado.
6. **Dictamen:** `out` → RECHAZADO; cualquier `warn` → EN LÍMITE; todo `ok` → APROBADO.
7. **Reportes:** HTML autocontenido, sin dependencias externas, con fecha, versión y
   disclaimer.
8. **Redondeo:** por variable desde `specs.json`; unidades siempre visibles.
9. **Rendimiento:** modelo cacheado; búsquedas y barridos cacheados por hash de entradas.

---

## 8. Riesgos y mitigaciones

| Riesgo | Mitigación implementada |
|---|---|
| Dictamen roto en el óptimo | Dataset y modelo reentrenados; verificación automática en `build_assets.py` |
| Límites de salida en código | `specs.json` como fuente única; editor en la app |
| Rangos de sliders vs ficha | Sliders derivados de `domain_min/max` (LSL/USL ± 15 %) |
| Orden de features hardcodeado | Construcción por nombre desde dict |
| Asume 4 salidas | Wrapper genérico por `targets` |
| Semáforo sin color | Colores explícitos + icono + texto + borde |
| Layout no responsive | Sidebar real + `st.navigation` |
| Pickle frágil y versión sklearn | `joblib`, `metadata.json`, pin en `requirements.txt`, validación de esquema |
| Falsa precisión | Banda de dispersión entre árboles |
| Sin batch/reportes | Módulos Lotes y Reporte |
| Sin tests | `tests/test_core.py` con reglas de negocio y reproducibilidad |
| Dataset inexistente | Generador sintético reproducible y declarado |

---

## 9. Fases de implementación

| Fase | Contenido | Estado |
|---|---|---|
| F0 | Estructura, `requirements.txt`, generador y assets | Completa |
| F1 | Núcleo: specs, assets, model, predict, state, formatting | Completa |
| F2 | Componentes UI + Simulador | Completa |
| F3 | Optimizador + Sensibilidad | Completa |
| F4 | Especificaciones + Lotes + Modelo | Completa |
| F5 | Reportes, README, tests, verificación end-to-end | Completa |

## 10. Criterios de aceptación

- `python scripts/build_assets.py` termina sin errores y deja los 4 assets.
- El vector de targets produce dictamen APROBADO y las 4 salidas dentro de spec.
- `pytest` pasa el 100 % de los tests.
- La app arranca con `streamlit run app.py` sin warnings de versión ni excepciones.
- Las 6 pantallas renderizan con datos reales del asset.
- Un CSV de 100 lotes se procesa y exporta en menos de 10 s.
- El reporte HTML se descarga y abre sin conexión.

## 11. Operación

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/build_assets.py
streamlit run app.py
```

Despliegue recomendado: servidor interno o Streamlit Community Cloud con `assets/`
versionados. Para producción real: reemplazar el dataset sintético por datos de planta,
reentrenar, congelar versión y añadir autenticación y logging.
