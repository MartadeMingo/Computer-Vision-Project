
from fps import ContadorFPS
import cv2
import numpy as np
import time


# HSV color ranges
COLOR_RANGES = {}

# BGR colors for visualization
COLORS_BGR = {
    "rosa": (180, 105, 255),
    "azul": (255, 0, 0),
    "morado": (255, 0, 255),
    "amarillo": (0, 255, 255)
}

# Detection parameters
MIN_AREA = 300
STABLE_TIME = 1.5
WAIT_TIME = 3
BLOCK_TIME = 1.0


def detect_colors(frame):

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    total_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    detections = {}

    kernel = np.ones((5, 5), np.uint8)

    for color, ranges in COLOR_RANGES.items():

        color_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

        for lower, upper in ranges:

            mask = cv2.inRange(
                hsv,
                np.array(lower),
                np.array(upper)
            )

            color_mask = cv2.bitwise_or(
                color_mask,
                mask
            )

        color_mask = cv2.morphologyEx(
            color_mask,
            cv2.MORPH_OPEN,
            kernel
        )

        color_mask = cv2.morphologyEx(
            color_mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        total_mask = cv2.bitwise_or(
            total_mask,
            color_mask
        )

        contours, _ = cv2.findContours(
            color_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        best_contour = None
        largest_area = MIN_AREA

        for contour in contours:

            area = cv2.contourArea(contour)

            if area > largest_area:
                largest_area = area
                best_contour = contour

        if best_contour is not None:

            moments = cv2.moments(best_contour)

            if moments["m00"] != 0:

                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])

                detections[color] = (cx, cy)

            else:
                detections[color] = None

        else:
            detections[color] = None

    detected_colors_image = cv2.bitwise_and(
        frame,
        frame,
        mask=total_mask
    )

    return detections, detected_colors_image


# Function that checks the entered password
def check_password(password, color_ranges):

    global COLOR_RANGES

    COLOR_RANGES = {
        color: [ranges]
        for color, ranges in color_ranges.items()
    }

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("No se ha podido abrir la cámara.")
        return False

    index = 0
    current_color = None
    color_start_time = None

    start_time = time.time()
    last_detection_time = 0

    started = False
    result = False
    fps_counter = ContadorFPS()

    while True:

        ok, frame = camera.read()

        if not ok:
            print("No se ha podido recibir la imagen.")
            break

        current_time = time.time()

        detections, detected_colors_image = detect_colors(frame)

        # Initial countdown
        if not started:

            remaining_time = WAIT_TIME - (current_time - start_time)

            if remaining_time <= 0:
                started = True
                print("Introduce la contraseña.")

            else:

                cv2.putText(
                    frame,
                    f"Comenzamos en: {remaining_time:.1f}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2
                )

        detected_color = None

        # Find the marker that is highest in the image
        if started:

            candidates = []

            for color, center in detections.items():

                if center is not None:

                    cx, cy = center
                    candidates.append((cy, color, cx))

            if candidates:

                candidates.sort(key=lambda x: x[0])

                cy, detected_color, cx = candidates[0]

                cv2.circle(
                    frame,
                    (cx, cy),
                    12,
                    COLORS_BGR[detected_color],
                    -1
                )

                cv2.putText(
                    frame,
                    detected_color,
                    (cx + 15, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    COLORS_BGR[detected_color],
                    2
                )

        # Check password
        if started:

            if current_time - last_detection_time >= BLOCK_TIME:

                if detected_color is not None:

                    if detected_color != current_color:

                        current_color = detected_color
                        color_start_time = current_time

                    else:

                        color_duration = current_time - color_start_time

                        if color_duration >= STABLE_TIME:

                            print("Color detectado:", detected_color)

                            expected_color = password[index]

                            if detected_color == expected_color:

                                index += 1
                                last_detection_time = current_time

                                if index == len(password):

                                    print("¡CONTRASEÑA CORRECTA!")
                                    result = True
                                    break

                                else:

                                    print("Correcto. Ya puedes poner el siguiente.")

                                    current_color = None
                                    color_start_time = None

                            else:

                                print("¡CONTRASEÑA INCORRECTA!")
                                result = False
                                break

                else:

                    current_color = None
                    color_start_time = None

        fps_counter.dibujar(frame)

        # Display windows
        cv2.imshow("Camara", frame)
        cv2.imshow("Colores detectados", detected_colors_image)

        # Exit by pressing Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

    return result
