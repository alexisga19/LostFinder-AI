# LostFinder AI

LostFinder AI es una aplicación web desarrollada con Flask que permite reportar objetos perdidos, analizarlos con Azure Computer Vision y registrar sus datos para facilitar su búsqueda.

## Características

- Registro de objetos mediante carga de imágenes o captura desde cámara.
- Vista previa de la fotografía antes de enviarla.
- Análisis automático de imágenes con Azure Computer Vision.
- Generación de nombre, descripción, etiquetas y nivel de confianza.
- Almacenamiento de imágenes en Azure Blob Storage.
- Registro histórico en una base de datos SQLite.
- Buscador por nombre, descripción y etiquetas.
- Diseño adaptable para escritorio, tablet y dispositivos móviles.
- Página de resultados con detalles del objeto registrado.
- Interfaz de carga con estados visuales durante el análisis.

## Tecnologías

- Python 3.11
- Flask
- SQLite
- Azure Computer Vision
- Azure Blob Storage
- HTML5 y Jinja2
- CSS moderno responsive
- JavaScript

## Arquitectura

```text
Navegador
   |
   v
Flask (app.py)
   |             \
   |              -> Azure Computer Vision (análisis)
   |
   +-> Azure Blob Storage (archivo de imagen)
   |
   +-> SQLite (metadatos del reporte)
```

El flujo principal es:

1. El usuario selecciona una fotografía y completa ubicación y nombre.
2. Flask valida el archivo y lo guarda temporalmente.
3. Azure Computer Vision analiza la imagen y devuelve descripción y etiquetas.
4. La fotografía se publica en Azure Blob Storage.
5. Nombre, descripción, etiquetas, confianza y datos del reporte se guardan en SQLite.
6. El usuario es redirigido a la página con el resultado del análisis.

## Requisitos

- Python 3.10 o superior.
- Cuenta de Azure con Azure Computer Vision habilitado.
- Cuenta de almacenamiento de Azure con un contenedor configurado.

## Configuración

Instalar las dependencias:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Crear un archivo `.env` en la raíz del proyecto:

```env
AZURE_COMPUTER_VISION_KEY=tu_clave
AZURE_COMPUTER_VISION_ENDPOINT=https://tu-recurso.cognitiveservices.azure.com/
AZURE_BLOB_CONNECTION_STRING=tu_cadena_de_conexion
AZURE_BLOB_CONTAINER_NAME=nombre_del_contenedor
```

Ejecutar la aplicación:

```bash
python app.py
```

La aplicación estará disponible en `http://127.0.0.1:5000`.

## Variables de entorno

| Variable | Descripción |
|---|---|
| `AZURE_COMPUTER_VISION_KEY` | Clave del recurso Azure Computer Vision |
| `AZURE_COMPUTER_VISION_ENDPOINT` | URL del endpoint del recurso |
| `AZURE_BLOB_CONNECTION_STRING` | Cadena de conexión de la cuenta de Azure Storage |
| `AZURE_BLOB_CONTAINER_NAME` | Nombre del contenedor donde se almacenan las imágenes |

## Formatos admitidos

El sistema acepta imágenes con extensiones `JPG`, `JPEG` y `PNG`. El tamaño máximo por solicitud es de 16 MB.

## Estructura del proyecto

```text
LostFinder-AI/
├── app.py                  # Aplicación, rutas y conexión con servicios Azure
├── config.py               # Lectura de configuración desde variables de entorno
├── requirements.txt        # Dependencias de Python
├── README.md               # Documentación del proyecto
├── static/
│   ├── css/style.css       # Sistema visual responsive
│   └── js/main.js          # Vista previa e interacción del formulario
├── templates/
│   ├── base.html           # Plantilla y navegación compartida
│   ├── index.html          # Página principal
│   ├── upload.html         # Formulario de reporte
│   ├── results.html        # Resultado del análisis
│   └── search.html         # Búsqueda y listado de objetos
└── .github/workflows/       # Despliegue automático a Azure App Service
```

## Base de datos

SQLite crea automáticamente la tabla `objetos` y guarda:

- Identificador.
- Nombre detectado.
- Descripción generada.
- Etiquetas.
- Confianza del análisis.
- URL de la imagen.
- Fecha del registro.
- Lugar indicado.
- Usuario que reporta.

Las carpetas `uploads/` y `database/` se generan automáticamente durante el arranque.

## Despliegue

El proyecto incluye un workflow de GitHub Actions para desplegarlo en Azure App Service. Para utilizarlo es necesario configurar en GitHub los secretos y variables requeridos por el workflow, además de registrar las variables de entorno de Azure en la aplicación desplegada.

No se deben subir al repositorio el archivo `.env`, claves, cadenas de conexión ni credenciales.

## Comentarios y mantenimiento

- `app.py` contiene docstrings para las rutas, la base de datos y las funciones de Azure.
- `config.py` documenta la lectura de configuración.
- `main.js` explica las interacciones de la interfaz y sus funciones.
- Las plantillas HTML comparten `base.html`, lo que permite modificar navegación y estructura común desde un solo archivo.
