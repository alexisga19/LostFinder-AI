"""Carga y expone la configuración de servicios externos.

Las credenciales se leen desde variables de entorno (o desde un archivo
`.env` durante el desarrollo) y no se incluyen directamente en el código.
"""

import os
from dotenv import load_dotenv

load_dotenv()

COMPUTER_VISION_KEY = os.getenv("AZURE_COMPUTER_VISION_KEY")
COMPUTER_VISION_ENDPOINT = os.getenv("AZURE_COMPUTER_VISION_ENDPOINT")
BLOB_CONNECTION_STRING = os.getenv("AZURE_BLOB_CONNECTION_STRING")
BLOB_CONTAINER_NAME = os.getenv("AZURE_BLOB_CONTAINER_NAME")