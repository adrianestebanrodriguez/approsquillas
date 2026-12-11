# Landing para hosting compartido (cPanel)

Streamlit **no puede ejecutarse** en un hosting compartido tipo cPanel: necesita un proceso
Python persistente y WebSockets, y los planes compartidos solo ofrecen CGI/Passenger por
petición. Lo que sí puedes hacer es usar tu hosting para el dominio y la página de
presentación, y alojar la app en un servicio hecho para ello.

```
tudominio.com            →  landing/index.html  (tu cPanel)
app.tudominio.com        →  app Streamlit       (Streamlit Cloud / Render / HF)
```

## 1. Publicar la landing

1. En cPanel abre **Administrador de archivos** → `public_html`.
2. Sube `index.html` (o el contenido de esta carpeta) y sobrescribe el archivo por defecto.
3. Edita `index.html` y cambia la constante del final:

```js
const APP_URL = "https://tu-app.streamlit.app";
```

Mientras siga el marcador `TU-APP-AQUI`, los botones quedan deshabilitados y se muestra un
aviso, así que no se puede publicar roto por accidente.

La página es un único archivo: sin CDN, sin fuentes externas y sin dependencias. Funciona
igual en HTTP y HTTPS.

## 2. Publicar la app en otro sitio

Sigue `DEPLOY.md` (Streamlit Cloud, Hugging Face o Render). Es gratis en los dos primeros.

Para que quede bajo tu dominio, crea en cPanel un subdominio `app` y apúntalo al proveedor:

| Proveedor | Cómo enlazar el dominio |
|---|---|
| Render | Añade `app.tudominio.com` en **Settings → Custom Domains** y crea el CNAME que te indique. |
| Hugging Face | El Space no admite dominio propio en el plan gratuito; puedes poner Cloudflare delante. |
| Streamlit Cloud | No admite dominio propio; usa la URL `*.streamlit.app`. |
| VPS propio | `A` del subdominio a la IP y Caddy/Nginx con el dominio. |

## 3. Si tu proveedor dice que sí puede

Antes de intentarlo, pregunta o verifica estas tres cosas:

1. ¿Permiten **WebSockets**?
2. ¿Permiten **procesos persistentes** (no solo CGI)?
3. ¿Ofrecen **Python 3.11 o superior** con `pip install`?

Si alguna respuesta es “no”, Streamlit no funcionará ahí. El panel “Setup Python App” de
cPanel suele ejecutar aplicaciones WSGI bajo Passenger: sirve para Flask/Django, no para
Streamlit, que levanta su propio servidor con WebSocket.

## 4. Alternativa: dos páginas, mismo dominio

Si no quieres subdominio, la landing puede enlazar a la app externa directamente:

```html
<a class="btn btn-primary" href="https://tu-app.streamlit.app" target="_blank" rel="noopener">
  Abrir la aplicación
</a>
```

También puedes embeberla con `<iframe src="https://tu-app.streamlit.app?embed=true">`, pero
en móvil se ve apretada y añade un paso de carga; el botón es más claro.
