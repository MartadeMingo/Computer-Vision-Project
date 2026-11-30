
import math
import time
import cv2
from fps import ContadorFPS as FPSCounter
from HSV_calibration.detector_hsv import COLORS_BGR, detect_markers, draw_markers


# Target angles measured from the initial steering wheel position.
# Positive = right on screen. Negative = left. Zero = center.
TARGET_ANGLES = [15, -15, 30, -30, 0, 45, 20, -45, -20, 60, -60, 0]

GAME_COLORS = ("rosa", "morado")
SUCCESS_TIME = 0.6


def rotate_point(point, center, degrees):
    """Calculate the position of a marker after rotating around the center."""
    cx, cy = center
    dx = point[0] - cx
    dy = point[1] - cy
    angle = math.radians(degrees)

    # Positive angles produce clockwise rotation on the image.
    x = cx + dx * math.cos(angle) - dy * math.sin(angle)
    y = cy + dx * math.sin(angle) + dy * math.cos(angle)

    return round(x), round(y)


def get_orientation(centers):
    """Calculate the angle of the line from the purple marker to the pink marker."""
    vx, vy = centers["morado"]
    rx, ry = centers["rosa"]

    return math.degrees(math.atan2(ry - vy, rx - vx))


def draw_text(frame, message, row):
    """Draw readable text over the webcam image."""
    position = (12, 28 + 28 * row)
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(
        frame, message, position, font, 0.6,
        (0, 0, 0), 4, cv2.LINE_AA
    )
    cv2.putText(
        frame, message, position, font, 0.6,
        (255, 255, 255), 1, cv2.LINE_AA
    )


def start_training_mode(color_ranges):
    """Run the training mode using the HSV ranges calibrated in main.py."""
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        camera.release()
        print("No se ha podido abrir la webcam.")
        return False

    reference = None
    round_index = 0
    inside_since = None
    total_rounds = len(TARGET_ANGLES)

    fps_counter = FPSCounter()

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("No se ha podido leer la imagen de la webcam.")
                break

            # Detect markers using the HSV ranges calibrated in main.py.
            centers, _ = detect_markers(frame, color_ranges)
            draw_markers(frame, centers)

            if reference is None:
                draw_text(frame, "Pon el volante recto y pulsa ESPACIO", 0)

                missing_colors = [
                    color for color in GAME_COLORS
                    if centers.get(color) is None
                ]

                if missing_colors:
                    draw_text(frame, "Faltan: " + ", ".join(missing_colors), 1)
                else:
                    draw_text(frame, "Las marcas estan visibles", 1)

            elif round_index == total_rounds:
                draw_text(frame, "Entrenamiento completado", 0)
                draw_text(frame, f"Has superado las {total_rounds} rondas", 1)
                draw_text(frame, "ENTER: continuar | R: repetir", 2)

            else:
                target_angle = TARGET_ANGLES[round_index]

                if target_angle == 0:
                    instruction = "Vuelve al centro"
                else:
                    direction = "derecha" if target_angle > 0 else "izquierda"
                    instruction = f"{abs(target_angle)} grados a la {direction}"

                draw_text(
                    frame,
                    f"Ronda {round_index + 1}/{total_rounds}: {instruction}",
                    0
                )

                # Draw the target ring for each marker and check its position.
                both_inside = True

                for color in GAME_COLORS:
                    target_position = rotate_point(
                        reference[color], steering_center, target_angle
                    )

                    cv2.circle(
                        frame, target_position, ring_radius,
                        COLORS_BGR[color], 3, cv2.LINE_AA
                    )

                    actual_position = centers.get(color)

                    if (
                        actual_position is None
                        or math.dist(actual_position, target_position) > ring_radius
                    ):
                        both_inside = False

                missing_colors = [
                    color for color in GAME_COLORS
                    if centers.get(color) is None
                ]

                if missing_colors:
                    draw_text(
                        frame,
                        "Marca fuera de vista: " + ", ".join(missing_colors),
                        1
                    )
                else:
                    current_angle = get_orientation(centers) - initial_orientation
                    current_angle = (current_angle + 180) % 360 - 180
                    draw_text(
                        frame,
                        f"Giro actual: {current_angle:+.0f} grados",
                        1
                    )

                if both_inside:
                    current_time = time.monotonic()

                    if inside_since is None:
                        inside_since = current_time

                    draw_text(frame, "Bien, manten el volante ahi", 2)

                    if current_time - inside_since >= SUCCESS_TIME:
                        round_index += 1
                        inside_since = None
                else:
                    # Reset the timer if a marker leaves its target ring.
                    inside_since = None

            fps_counter.dibujar(frame)
            cv2.imshow("Modo entrenamiento", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            if round_index == total_rounds and key in (10, 13):
                break

            if key == ord("r"):
                reference = None
                round_index = 0
                inside_since = None

            if key == ord(" ") and reference is None:
                if all(
                    centers.get(color) is not None
                    for color in GAME_COLORS
                ):
                    reference = centers.copy()

                    points = [
                        reference[color]
                        for color in GAME_COLORS
                    ]

                    # Calculate the center of the steering wheel.
                    steering_center = (
                        sum(x for x, y in points) / len(points),
                        sum(y for x, y in points) / len(points),
                    )

                    initial_orientation = get_orientation(reference)

                    # Adjust the target ring size to the steering wheel.
                    diameter = math.dist(
                        reference["rosa"],
                        reference["morado"]
                    )
                    ring_radius = max(8, round(0.06 * diameter))

    finally:
        camera.release()
        cv2.destroyAllWindows()

    return round_index == total_rounds
