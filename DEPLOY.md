# Publicar OptiRosquilla Pro en la web

Guía de despliegue con cuatro caminos, de más simple a más controlado. Todos sirven la
misma app (`app.py`) y el mismo modelo; cambia el proveedor y el nivel de aislamiento.

---

## 0. Antes de publicar

Checklist rápido:

- [ ] `assets/` está completo: `model.joblib`, `specs.json`, `metadata.json`, `test_sample.csv`.
- [ ] `pytest` pasa en local (`python -m pytest tests -q`).
- [ ] No hay secretos: la app no usa claves ni bases de datos.
- [ ] `ORP_ALLOW_SPEC_EDIT=0` en producción (ver §5).
- [ ] El aviso de datos sintéticos es visible (ya está en el sidebar y en la pantalla Modelo).
- [ ] Los archivos heredados (`app (1).py`, `rosquillas_app_assets.pkl`, 43 MB) **no** se publican:
      ya están en `.gitignore` y `.dockerignore`.

**Tamaño del despliegue:** ~9 MB de código y assets, más dependencias. No hay límites de
subida problemáticos en ningún proveedor de esta lista.

---

## 1. Streamlit Community Cloud (gratis, la vía más corta)

Requiere una cuenta de GitHub y el repositorio publicado.

```powershell
cd C:\Users\Usuario\OneDrive\Desktop\approsquillas
git init
git add .
git commit -m "OptiRosquilla Pro 2.0"
git branch -M main
git remote add origin https://github.com/<tu-usuario>/optirosquilla.git
git push -u origin main
```

1. Entra en <https://share.streamlit.io> → **New app**.
2. Elige el repositorio, rama `main` y archivo `app.py`.
3. En **Advanced settings** selecciona Python 3.14 si está disponible; si solo ofrece 3.13,
   el modelo igual carga, pero la opción Docker (§3) elimina cualquier duda de compatibilidad.
4. **Deploy**. La primera construcción tarda unos minutos.

### Poner la ficha en solo lectura

El panel de Streamlit Cloud inyecta los secretos como `st.secrets`, no como variables de
entorno. La app admite ambos, así que basta con:

1. En la app publicada: menú **⋮ → Settings → Secrets**.
2. Pega:

```toml
ORP_ALLOW_SPEC_EDIT = "0"
```

3. Guarda. La app se reinicia y los botones **Guardar ficha** y **Restaurar de fábrica**
   quedan deshabilitados.

### Notas

- **Compatibilidad del modelo.** El `.joblib` se serializó con scikit-learn 1.9; si el
  servidor instala otra versión (p. ej. 1.10 en Python 3.14, que no tiene wheel de 1.9), el
  pickle no se puede leer. La app detecta el fallo y **reconstruye el modelo en memoria**
  con el dataset versionado (`data/rosquillas_sintetico.csv`), la misma semilla y los mismos
  hiperparámetros, sin escribir en disco. Esa primera carga tarda ~30–60 s extra y la
  pantalla Modelo lo indica con un aviso 🔧.
- El plan gratuito **duerme** la app tras un rato sin uso: la primera visita tarda ~30 s.
- El sistema de archivos es efímero y compartido entre visitantes: un cambio de ficha se
  perdería al reiniciar y afectaría a todos mientras viva el contenedor. De ahí el modo solo
  lectura.
- La URL queda como `https://<nombre>.streamlit.app`. No admite dominio propio.
- Si algo falla tras un cambio, usa **⋮ → Reboot app** (y **Clear cache** si el problema es
  de datos). El registro de arranque está en **Manage app**.
- Los assets (`model.joblib` y compañía) deben estar **en el repositorio**: no los excluyas
  con `.gitignore`.

---

## 2. Hugging Face Spaces (gratis, más memoria)

Buena opción si el plan de Streamlit Cloud se queda corto de RAM. Los Spaces gratuitos dan
16 GB.

1. Crea una cuenta en <https://huggingface.co> y un **New Space** con SDK **Streamlit**.
2. Sube el contenido del proyecto al repositorio del Space (o conéctalo a GitHub).
3. En el `README.md` del Space añade este encabezado YAML como **primeras líneas**:

```yaml
---
title: OptiRosquilla Pro
emoji: 🥯
colorFrom: teal
colorTo: green
sdk: streamlit
app_file: app.py
pinned: false
---
```

4. El Space instala `requirements.txt` y arranca `app.py` automáticamente.

Advertencia: es un Space público por defecto. Si el contenido no debe ser público, usa la
opción Docker en un proveedor privado o un Space privado (plan de pago).

---

## 3. Render / Railway con Docker (recomendado para algo serio)

El `Dockerfile` incluido **reconstruye el dataset y el modelo dentro de la imagen** y ejecuta
las pruebas durante el build. Así el `.joblib` siempre es compatible con la versión de
Python/scikit-learn que realmente corre en el servidor.

### Probar la imagen en local

```powershell
docker build -t optirosquilla .
docker run --rm -p 8501:8501 -e ORP_ALLOW_SPEC_EDIT=0 optirosquilla
# abre http://localhost:8501
```

### Render

1. Sube el repositorio a GitHub (paso 1).
2. En <https://render.com> → **New** → **Blueprint** y selecciona el repo: detecta
   `render.yaml` y crea el servicio.
3. O manualmente: **New Web Service** → Docker → health check `/_stcore/health`.
4. Añade la variable `ORP_ALLOW_SPEC_EDIT=0`.

El plan gratuito de Render tiene 512 MB de RAM y duerme el servicio; para uso real usa
**Starter** (2 GB). Railway funciona igual: **New Project → Deploy from repo**, puerto desde
la variable `PORT` (la app ya la lee).

---

## 4. Servidor propio (VPS) con HTTPS

Para control total, dominio propio y sin límites de plataforma.

```bash
# en el servidor (Ubuntu 24.04, con Docker instalado)
git clone https://github.com/<tu-usuario>/optirosquilla.git
cd optirosquilla
docker build -t optirosquilla .
docker run -d --name optirosquilla --restart unless-stopped \
  -p 127.0.0.1:8501:8501 -e ORP_ALLOW_SPEC_EDIT=0 optirosquilla
```

Luego publica con Caddy (TLS automático):

```caddyfile
rosquillas.tudominio.com {
    reverse_proxy 127.0.0.1:8501
}
```

```bash
sudo caddy reload --config /etc/caddy/Caddyfile
```

Si además quieres restringir el acceso, añade autenticación básica en Caddy
(`basicauth`) o pon la app detrás de Cloudflare Access.

---

## 5. Variables de entorno

| Variable | Valor en producción | Efecto |
|---|---|---|
| `ORP_ALLOW_SPEC_EDIT` | `0` | Oculta el guardado de ficha; evita que un usuario cambie los límites de todos. |
| `STREAMLIT_BROWSER_GATHER_USAGE_STATS` | `false` | Sin telemetría. |
| `PORT` | lo inyecta el proveedor | Puerto de escucha (el `CMD` del Dockerfile lo usa). |

Con `ORP_ALLOW_SPEC_EDIT=0` la pantalla **Especificaciones** sigue mostrando y permitiendo
descargar la ficha, pero los botones **Guardar** y **Restaurar** quedan deshabilitados.

---

## 6. Verificación después de publicar

1. La URL responde y carga el simulador con dictamen **APROBADO**.
2. `/_stcore/health` responde `ok` (health check de la plataforma).
3. Las seis pantallas abren sin error: Simulador, Optimizador, Sensibilidad,
   Especificaciones, Lotes masivos, Modelo.
4. Sube la plantilla CSV en **Lotes masivos** y descarga el XLSX.
5. Descarga el reporte HTML de un lote y ábrelo sin conexión.

---

## 7. Límites que debes conocer

- **Multiusuario y ficha compartida.** `assets/specs.json` es un archivo del servidor. Si se
  permite guardar, el cambio afecta a todas las sesiones y se pierde al reiniciar el
  contenedor. Por eso el modo publicación lo bloquea.
- **Sin autenticación.** Cualquiera con la URL entra. Para uso interno, protégela con
  Cloudflare Access, básica en el proxy o un Space privado.
- **Estado por sesión.** Historial, optimización y lotes viven en la sesión del navegador;
  no se guardan en servidor.
- **Datos sintéticos.** El modelo reproduce un generador calibrado, no una planta real. Para
  producción: sustituir el dataset, reentrenar y congelar la versión.
- **Recursos.** Predicción y optimización son CPU. 1 vCPU / 2 GB es suficiente para uso
  moderado; el arranque consume ~300–500 MB por importar pandas/scikit-learn.

---

## 8. Actualizar una versión publicada

```powershell
# tras cambiar código o ficha
python -m pytest tests -q
python scripts/build_assets.py --force   # si cambió el modelo o el generador
git add .
git commit -m "v2.0.1"
git push
```

- Streamlit Cloud, Render y Railway redespliegan al hacer push.
- En VPS: `git pull && docker build -t optirosquilla . && docker restart ...`
  (o recrea el contenedor).
- Si cambias de modelo, sube también `assets/model.joblib` y `assets/metadata.json`; el
  contrato de arranque falla si las columnas no coinciden con la ficha.

---

## 9. Coste orientativo

| Opción | Coste | Notas |
|---|---|---|
| Streamlit Community Cloud | Gratis | Duerme por inactividad; RAM limitada. |
| Hugging Face Spaces | Gratis | 16 GB; público por defecto. |
| Render Starter | ~7 USD/mes | Sin sueño, 2 GB, dominio propio. |
| VPS pequeño | ~5–10 USD/mes | Control total; tú mantienes TLS y sistema. |

Para una demo o docencia, empieza por Streamlit Cloud. Para uso interno con datos reales,
Docker en Render o VPS con acceso restringido.

---

## 10. Hosting compartido (cPanel): qué sí y qué no

Streamlit **no corre** en un plan compartido tipo cPanel: necesita un proceso Python
persistente y WebSockets, y estos planes solo ofrecen CGI/Passenger por petición. El panel
“Setup Python App” sirve para Flask/Django (WSGI), no para Streamlit.

Lo que sí puedes hacer con tu hosting:

1. Publicar la app en Streamlit Cloud, Hugging Face o Render (gratis).
2. Usar cPanel para el dominio y una landing propia: `landing/index.html`
   (instrucciones en `landing/README.md`).
3. Si quieres la app bajo tu dominio, crear un subdominio `app.tudominio.com` y apuntarlo al
   proveedor (Render lo permite con CNAME; Streamlit Cloud y HF gratis, no).

Antes de descartar el hosting, confirma con el proveedor: ¿WebSockets? ¿procesos
persistentes? ¿Python 3.11+ con `pip`? Si algo es “no”, la app no puede vivir ahí.

---

## 11. Podman (sin Docker)

Podman es compatible con la CLI de Docker y no necesita demonio. En rootless funciona sin
privilegios y publica el 8501 sin problema (solo los puertos < 1024 requieren ajustes).

### Construir y ejecutar

```bash
podman build -t localhost/optirosquilla:2.0.0 .
podman run -d --name optirosquilla --restart unless-stopped \
  -p 8501:8501 -e ORP_ALLOW_SPEC_EDIT=0 localhost/optirosquilla:2.0.0
# http://localhost:8501
```

El `Dockerfile` se interpreta tal cual: Buildah/Podman leen el mismo `.dockerignore` y
reconstruyen el modelo dentro de la imagen.

### Con Compose

```bash
podman compose up -d --build     # Podman 5 con docker-compose o podman-compose
podman compose logs -f
podman compose down
```

El `compose.yaml` incluido fija `ORP_ALLOW_SPEC_EDIT=0`, el healthcheck y el reinicio
automático.

### Arranque automático con systemd (Quadlet)

Recomendado en un servidor: el contenedor se levanta solo al arrancar la máquina y se
reinicia si falla.

```bash
podman build -t localhost/optirosquilla:2.0.0 .
mkdir -p ~/.config/containers/systemd
cp deploy/optirosquilla.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user enable --now optirosquilla.container
loginctl enable-linger "$USER"

systemctl --user status optirosquilla
podman logs -f optirosquilla
```

En sistemas con Podman antiguo (sin Quadlet) usa `podman generate systemd --new`.

### HTTPS delante del contenedor

Lo más simple es Caddy en el host (`deploy/Caddyfile`), y cambiar en la unidad Quadlet:

```ini
PublishPort=127.0.0.1:8501:8501
```

Así el puerto no queda expuesto y solo el proxy habla con él. Caddy gestiona el certificado
automáticamente.

### Windows y macOS

Podman corre dentro de una máquina Linux (`podman machine`):

```powershell
podman machine init      # solo la primera vez
podman machine start
podman build -t localhost/optirosquilla:2.0.0 .
```

Para construir rápido, trabaja desde WSL con el repositorio dentro del sistema de archivos
Linux (`~/optirosquilla`), no sobre `/mnt/c/...`: así se evita la lentitud del montaje de
Windows.

### Actualizar

```bash
git pull
podman build -t localhost/optirosquilla:2.0.0 .
systemctl --user restart optirosquilla      # o: podman compose up -d
```

**Nota:** Podman necesita el kernel y namespaces del anfitrión. En un hosting compartido
(cPanel) no se puede ejecutar; ahí aplica la sección 10 (landing + app externa).


