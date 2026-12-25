/**
 * Configura interacciones visuales disponibles en todas las páginas.
 * - Muestra una vista previa de la imagen seleccionada.
 * - Evita enviar el formulario dos veces mientras se procesa.
 * - Mejora el estado activo de la navegación.
 */
document.addEventListener('DOMContentLoaded', function () {
    const inputImagen = document.getElementById('input-imagen');

    if (inputImagen) {
        inputImagen.addEventListener('change', function () {
            const archivo = this.files[0];
            if (!archivo) return;

            let preview = document.getElementById('preview-img');
            if (!preview) {
                preview = document.createElement('img');
                preview.id = 'preview-img';
                preview.className = 'preview-img';
                preview.alt = 'Vista previa de la imagen seleccionada';
                const contenedor = document.getElementById('preview-contenedor');
                contenedor.appendChild(preview);
            }

            const reader = new FileReader();
            reader.onload = function (e) {
                preview.src = e.target.result;
                document.getElementById('preview-contenedor').classList.add('visible');
            };
            reader.readAsDataURL(archivo);
        });
    }

    const formulario = document.querySelector('[data-upload-form]');
    if (formulario) {
        formulario.addEventListener('submit', function () {
            const boton = formulario.querySelector('[type="submit"]');
            boton.disabled = true;
            boton.classList.add('is-loading');
            boton.textContent = 'Analizando imagen...';
        });
    }
});

/**
 * Abre el selector de archivo para galería o cámara.
 * @param {'camara'|'galeria'} tipo Acción que debe ejecutar el selector.
 */
function activarOpcion(tipo) {
    const input = document.getElementById('input-imagen');

    if (tipo === 'camara') {
        input.setAttribute('capture', 'environment');
    } else {
        input.removeAttribute('capture');
    }

    input.click();
}