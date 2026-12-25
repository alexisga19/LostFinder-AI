"""Aplicación web principal de LostFinder AI.

Este módulo conecta Flask con Azure Blob Storage, Azure Computer Vision
y una base de datos SQLite. Expone las rutas para registrar, consultar y
buscar objetos perdidos.
"""

import os
import uuid
import sqlite3
from flask import Flask, render_template, request, redirect, url_for
from azure.storage.blob import BlobServiceClient
from azure.cognitiveservices.vision.computervision import ComputerVisionClient
from azure.cognitiveservices.vision.computervision.models import VisualFeatureTypes
from msrest.authentication import CognitiveServicesCredentials
import config

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB máximo

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Se crean al iniciar la aplicación para que funcione tanto con
# `python app.py` como con un servidor WSGI externo.
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('database', exist_ok=True)

# ──────────────────────────────────────────────
# CLIENTES DE AZURE
# ──────────────────────────────────────────────

vision_client = ComputerVisionClient(
    config.COMPUTER_VISION_ENDPOINT,
    CognitiveServicesCredentials(config.COMPUTER_VISION_KEY)
)

blob_service_client = BlobServiceClient.from_connection_string(
    config.BLOB_CONNECTION_STRING
)

# ──────────────────────────────────────────────
# BASE DE DATOS SQLITE
# ──────────────────────────────────────────────

def init_db():
    """Crea la tabla principal si todavía no existe.

    SQLite se utiliza como almacenamiento sencillo de los registros.
    La función es segura para ejecutarla varias veces.
    """
    conn = sqlite3.connect('database/lostfinder.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS objetos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nombre TEXT,
            descripcion TEXT,
            etiquetas TEXT,
            confianza REAL,
            imagen_url TEXT,
            fecha TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            lugar TEXT,
            usuario TEXT
        )
    ''')
    conn.commit()
    conn.close()

def get_db():
    """Abre una conexión SQLite y habilita el acceso por nombre de columna."""
    conn = sqlite3.connect('database/lostfinder.db')
    conn.row_factory = sqlite3.Row
    return conn


init_db()

# ──────────────────────────────────────────────
# FUNCIONES AUXILIARES
# ──────────────────────────────────────────────

def allowed_file(filename):
    """Indica si el nombre de archivo tiene una extensión permitida."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def subir_a_blob(ruta_local, nombre_archivo):
    """Sube una imagen a Azure Blob Storage y devuelve su URL pública.

    Args:
        ruta_local: Ruta temporal del archivo en el servidor.
        nombre_archivo: Nombre único con el que se guardará el blob.

    Returns:
        URL pública construida para el contenedor configurado.
    """
    blob_client = blob_service_client.get_blob_client(
        container=config.BLOB_CONTAINER_NAME,
        blob=nombre_archivo
    )
    with open(ruta_local, 'rb') as data:
        blob_client.upload_blob(data, overwrite=True)

    url = f"https://{blob_service_client.account_name}.blob.core.windows.net/{config.BLOB_CONTAINER_NAME}/{nombre_archivo}"
    return url


def analizar_imagen(ruta_local):
    """Analiza una imagen y extrae nombre, descripción y etiquetas.

    Args:
        ruta_local: Ruta de la imagen que será enviada a Azure.

    Returns:
        Diccionario con nombre, descripción, etiquetas separadas por comas
        y nivel de confianza del análisis.
    """
    with open(ruta_local, 'rb') as imagen:
        caracteristicas = [
            VisualFeatureTypes.description,
            VisualFeatureTypes.tags,
            VisualFeatureTypes.objects
        ]
        resultado = vision_client.analyze_image_in_stream(imagen, caracteristicas)

    # Descripción general
    descripcion = ""
    if resultado.description and resultado.description.captions:
        descripcion = resultado.description.captions[0].text

    # Etiquetas detectadas
    etiquetas = [tag.name for tag in resultado.tags if tag.confidence > 0.7]

    # Objeto principal detectado
    nombre_objeto = etiquetas[0] if etiquetas else "Objeto desconocido"

    # Confianza del primer objeto
    confianza = resultado.tags[0].confidence * 100 if resultado.tags else 0

    return {
        "nombre": nombre_objeto,
        "descripcion": descripcion,
        "etiquetas": ", ".join(etiquetas),
        "confianza": round(confianza, 2)
    }

# ──────────────────────────────────────────────
# RUTAS
# ──────────────────────────────────────────────

@app.route('/')
def index():
    """Muestra la portada y los seis registros más recientes."""
    db = get_db()
    objetos = db.execute('SELECT * FROM objetos ORDER BY fecha DESC LIMIT 6').fetchall()
    db.close()
    return render_template('index.html', objetos=objetos)


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    """Gestiona el formulario de reporte y su procesamiento.

    GET muestra el formulario. POST valida el archivo, lo analiza,
    lo publica en Azure y guarda el registro en SQLite.
    """
    if request.method == 'POST':
        archivo = request.files.get('imagen')
        lugar = request.form.get('lugar', 'No especificado')
        usuario = request.form.get('usuario', 'Anónimo')

        if not archivo or not allowed_file(archivo.filename):
            return render_template('upload.html', error="Solo se permiten imágenes JPG o PNG.")

        # Guardar imagen temporalmente
        nombre_unico = f"{uuid.uuid4().hex}_{archivo.filename}"
        ruta_temporal = os.path.join(app.config['UPLOAD_FOLDER'], nombre_unico)
        archivo.save(ruta_temporal)

        # Analizar con Computer Vision
        analisis = analizar_imagen(ruta_temporal)

        # Subir a Blob Storage
        imagen_url = subir_a_blob(ruta_temporal, nombre_unico)

        # Eliminar archivo temporal
        os.remove(ruta_temporal)

        # Guardar en base de datos
        db = get_db()
        db.execute('''
            INSERT INTO objetos (nombre, descripcion, etiquetas, confianza, imagen_url, lugar, usuario)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            analisis['nombre'],
            analisis['descripcion'],
            analisis['etiquetas'],
            analisis['confianza'],
            imagen_url,
            lugar,
            usuario
        ))
        db.commit()
        objeto_id = db.execute('SELECT last_insert_rowid()').fetchone()[0]
        db.close()

        return redirect(url_for('resultado', objeto_id=objeto_id))

    return render_template('upload.html')


@app.route('/resultado/<int:objeto_id>')
def resultado(objeto_id):
    """Muestra el detalle de un objeto identificado por su ID."""
    db = get_db()
    objeto = db.execute('SELECT * FROM objetos WHERE id = ?', (objeto_id,)).fetchone()
    db.close()
    if not objeto:
        return redirect(url_for('index'))
    return render_template('results.html', objeto=objeto)


@app.route('/search')
def search():
    """Busca objetos por nombre, descripción o etiquetas."""
    query = request.args.get('q', '')
    db = get_db()
    if query:
        objetos = db.execute('''
            SELECT * FROM objetos
            WHERE nombre LIKE ? OR etiquetas LIKE ? OR descripcion LIKE ?
            ORDER BY fecha DESC
        ''', (f'%{query}%', f'%{query}%', f'%{query}%')).fetchall()
    else:
        objetos = db.execute('SELECT * FROM objetos ORDER BY fecha DESC').fetchall()
    db.close()
    return render_template('search.html', objetos=objetos, query=query)


# ──────────────────────────────────────────────
# INICIO
# ──────────────────────────────────────────────

if __name__ == '__main__':
    app.run(debug=True)