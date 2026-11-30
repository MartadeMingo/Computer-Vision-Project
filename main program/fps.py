
import time
import cv2


class FPSCounter:
    """Calculates the FPS of the main loop and displays it on the image."""

    def __init__(self, smoothing=0.9):
        self.previous_time = time.perf_counter()
        self.fps = 0.0
        self.smoothing = smoothing

    def update(self):
        current_time = time.perf_counter()
        dt = current_time - self.previous_time
        self.previous_time = current_time

        if dt > 0:
            instant_fps = 1.0 / dt

            if self.fps == 0.0:
                self.fps = instant_fps
            else:
                # Exponential moving average to reduce fluctuations.
                self.fps = (
                    self.smoothing * self.fps
                    + (1 - self.smoothing) * instant_fps
                )

        return self.fps

    def draw(self, image, position=None):
        self.update()

        if position is None:
            position = (image.shape[1] - 130, 28)

        text = f"FPS: {self.fps:.0f}"
        font = cv2.FONT_HERSHEY_SIMPLEX

        cv2.putText(
            image, text, position, font, 0.6,
            (0, 0, 0), 4, cv2.LINE_AA
        )
        cv2.putText(
            image, text, position, font, 0.6,
            (0, 255, 0), 1, cv2.LINE_AA
        )
