"""
Copia de seguridad de checkpoints en Google Drive desde Kaggle.

Por qué: si una sesión de Kaggle se corta, lo que hay en /kaggle/working se pierde (salvo que se
guarde la versión). Subiendo last.pt / best.pt a Drive cada N épocas se puede reanudar siempre.

Autenticación: OAuth de TU cuenta de Google con el permiso mínimo 'drive.file' (la app solo ve
los ficheros y carpetas que ella misma crea, no el resto de tu Drive). Se necesitan tres
"Secrets" de Kaggle (Add-ons -> Secrets), activados en el notebook:
    GDRIVE_CLIENT_ID, GDRIVE_CLIENT_SECRET, GDRIVE_REFRESH_TOKEN
(cómo obtenerlos: docs/drive_kaggle.md). Fuera de Kaggle se leen de variables de entorno.
El notebook necesita "Internet on".

Nunca rompe el entrenamiento: si falta algo o falla la subida, avisa y sigue.

    from src.drive_backup import DriveBackup
    drive = DriveBackup('oculomica_checkpoints', subfolder='unet_std')
    drive.upload_many([CKPT_DIR / 'last.pt', CKPT_DIR / 'best.pt'])
"""
import os
import time
from pathlib import Path

SCOPES = ['https://www.googleapis.com/auth/drive.file']
SECRET_NAMES = ('GDRIVE_CLIENT_ID', 'GDRIVE_CLIENT_SECRET', 'GDRIVE_REFRESH_TOKEN')
FOLDER_MIME = 'application/vnd.google-apps.folder'


def _get_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient          # solo existe en Kaggle
        return UserSecretsClient().get_secret(name)
    except ImportError:
        return os.environ[name]


class DriveBackup:
    def __init__(self, folder_name='oculomica_checkpoints', subfolder=None, enabled=True):
        self.service, self.folder_id = None, None
        if not enabled:
            print('Google Drive: desactivado en la configuración')
            return
        try:
            from google.oauth2.credentials import Credentials
            from googleapiclient.discovery import build
            cid, csec, tok = (_get_secret(n) for n in SECRET_NAMES)
            creds = Credentials(None, refresh_token=tok, client_id=cid, client_secret=csec,
                                token_uri='https://oauth2.googleapis.com/token', scopes=SCOPES)
            self.service = build('drive', 'v3', credentials=creds, cache_discovery=False)
            self.folder_id = self._folder(folder_name, None)
            if subfolder:
                self.folder_id = self._folder(subfolder, self.folder_id)
            print(f"Google Drive listo: Mi unidad/{folder_name}{'/' + subfolder if subfolder else ''}")
        except Exception as e:                                   # sin secrets, sin internet, token caducado...
            self.service = None
            print('⚠️ Google Drive desactivado (el entrenamiento sigue igual):', repr(e)[:300])

    @property
    def ok(self):
        return self.service is not None

    def _find(self, name, parent, folder=False):
        q = f"name = '{name}' and trashed = false"
        q += f" and mimeType = '{FOLDER_MIME}'" if folder else f" and mimeType != '{FOLDER_MIME}'"
        if parent:
            q += f" and '{parent}' in parents"
        r = self.service.files().list(q=q, fields='files(id)', spaces='drive').execute()['files']
        return r[0]['id'] if r else None

    def _folder(self, name, parent):
        fid = self._find(name, parent, folder=True)
        if fid:
            return fid
        body = {'name': name, 'mimeType': FOLDER_MIME}
        if parent:
            body['parents'] = [parent]
        return self.service.files().create(body=body, fields='id').execute()['id']

    def upload(self, path, name=None, retries=3):
        """Sube un fichero a la carpeta; si ya hay uno con el mismo nombre, lo SOBRESCRIBE
        (así Drive no se llena con copias). Devuelve True/False, nunca lanza excepción."""
        if not self.ok or not Path(path).exists():
            return False
        from googleapiclient.http import MediaFileUpload
        name = name or Path(path).name
        for i in range(retries):
            try:
                media = MediaFileUpload(str(path), resumable=True, chunksize=32 * 1024 * 1024)
                fid = self._find(name, self.folder_id)
                if fid:
                    self.service.files().update(fileId=fid, media_body=media).execute()
                else:
                    self.service.files().create(body={'name': name, 'parents': [self.folder_id]},
                                                media_body=media, fields='id').execute()
                return True
            except Exception as e:
                print(f'Drive: fallo subiendo {name} (intento {i + 1}/{retries}):', repr(e)[:200])
                time.sleep(5 * (i + 1))
        return False

    def upload_many(self, paths, tag=''):
        if not self.ok:
            return
        t0 = time.time()
        done = [Path(p).name for p in paths if self.upload(p)]
        print(f'Drive {tag}: subidos {done} en {time.time() - t0:.0f}s')
