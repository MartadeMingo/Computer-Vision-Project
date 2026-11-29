import time
import cv2


class ContadorFPS:
    """Calcula los FPS del bucle principal y los dibuja sobre la imagen."""

    def __init__(self, suavizado=0.9):
        self.anterior = time.perf_counter()
        self.fps = 0.0
        self.suavizado = suavizado

    def actualizar(self):
        ahora = time.perf_counter()
        dt = ahora - self.anterior
        self.anterior = ahora

        if dt > 0:
            instantaneo = 1.0 / dt
            if self.fps == 0.0:
                self.fps = instantaneo
            else:
                # Media móvil exponencial para que el número no parpadee
                self.fps = (
                    self.suavizado * self.fps
                    + (1 - self.suavizado) * instantaneo
                )

        return self.fps

    def dibujar(self, imagen, posicion=None):
        self.actualizar()

        if posicion is None:
            posicion = (imagen.shape[1] - 130, 28)

        texto = f"FPS: {self.fps:.0f}"
        fuente = cv2.FONT_HERSHEY_SIMPLEX

        cv2.putText(imagen, texto, posicion, fuente, 0.6,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(imagen, texto, posicion, fuente, 0.6,
                    (0, 255, 0), 1, cv2.LINE_AA)