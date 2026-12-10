# Copias de los checkpoints en Google Drive desde Kaggle

Se hace **una sola vez** (unos 15 minutos). Después, cualquier notebook que use `src/drive_backup.py` sube `last.pt`, `best.pt` y `history.csv` a `Mi unidad/oculomica_checkpoints/<modelo>/`.

El permiso que se pide es `drive.file`: la app **solo ve las carpetas y ficheros que ella misma crea**, no el resto de tu Drive.

**Nunca pegues estos valores en un chat, en el código ni en Git.** Solo van en los *Secrets* de Kaggle.

## 1 · Proyecto de Google Cloud
1. Entra en <https://console.cloud.google.com/> con tu cuenta de Google y crea un proyecto, por ejemplo `oculomica`.
2. Ve a **APIs y servicios → Biblioteca**, busca **Google Drive API** y pulsa **Habilitar**.

## 2 · Pantalla de consentimiento
1. Ve a **APIs y servicios → Pantalla de consentimiento de OAuth** (o **Google Auth Platform**). Elige tipo **Externo**, pon un nombre de app y tu correo.
2. En los permisos (scopes), añade `https://www.googleapis.com/auth/drive.file`.
3. **Publica la app**: estado de publicación "En producción", no "Prueba".
   - En modo *Prueba*, el token caduca a los **7 días** y dejaría de subir a mitad de proyecto.
   - Con solo `drive.file` no hace falta que Google verifique la app. Al autorizar te avisará de que la app no está verificada: pulsa *Configuración avanzada → Ir a…*. Es tu propia app.

## 3 · Credenciales OAuth
1. Ve a **APIs y servicios → Credenciales → Crear credenciales → ID de cliente de OAuth**.
2. Tipo **Aplicación web**. En *URI de redirección autorizados* añade `https://developers.google.com/oauthplayground`.
3. Guarda el **ID de cliente** y el **secreto del cliente**.

## 4 · Refresh token (sin instalar nada)
1. Abre <https://developers.google.com/oauthplayground>.
2. En el engranaje ⚙️ marca **Use your own OAuth credentials** y pega el ID y el secreto.
3. En *Step 1*, escribe `https://www.googleapis.com/auth/drive.file` en el cuadro de abajo y pulsa **Authorize APIs**. Entra con tu cuenta y acepta.
4. En *Step 2*, pulsa **Exchange authorization code for tokens** y copia el **Refresh token**.

## 5 · Secrets en Kaggle
1. En el notebook, ve a **Add-ons → Secrets → Add a new secret** y crea estos tres, con estos nombres exactos:
   - `GDRIVE_CLIENT_ID`
   - `GDRIVE_CLIENT_SECRET`
   - `GDRIVE_REFRESH_TOKEN`
2. Activa los tres en **cada** notebook que los use (el interruptor junto a cada secret).
3. En **Settings → Internet**, ponlo en **On**. Requiere tener el teléfono verificado en Kaggle.

## Comprobación
Al ejecutar la celda de entrenamiento debe salir `Google Drive listo: Mi unidad/oculomica_checkpoints/...`. Si sale `⚠️ Google Drive desactivado`, el entrenamiento sigue igual y el mensaje indica qué falta.

## Reanudar desde Drive
1. Descarga `last.pt` y `best.pt` de Drive.
2. Súbelos a Kaggle como dataset, en la misma carpeta.
3. Pon la ruta del `last.pt` en `RESUME_FROM`. El `best.pt` de la misma carpeta se recupera solo.
