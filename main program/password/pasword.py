import cv2
import numpy as np
import time

# HSV color ranges
COLOR_RANGES = {
    "rosa": [
        ((164, 73, 147), (175, 167, 255))
    ],
    "azul": [
        ((94, 95, 101), (107, 187, 199))
    ],
    "morado": [
        ((125, 50, 50), (160, 255, 255))
    ],
    "amarillo": [
        ((23, 47, 136), (35, 139, 250))
    ]
}

# Colors used to draw on the image (BGR)
COLORS_BGR = {
    "rosa": (180, 105, 255),
    "azul": (255, 0, 0),
    "morado": (255, 0, 255),
    "amarillo": (0, 255, 255)
}

# Password sequence
PASSWORD = ["azul", "amarillo", "rosa", "morado"]

# Detection parameters
MIN_AREA = 300
STABLE_TIME = 1.5
WAIT_TIME = 3
BLOCK_TIME = 1.0

# Initialize camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("No se ha podido abrir la cámara.")
    exit()

# Password variables
password_index = 0
current_color = None
color_start_time = None

start_time = time.time()
last_detection_time = 0

started = False
finished = False


def detect_colors(frame):

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Combined mask of all colors
    total_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

    detections = {}

    kernel = np.ones((5, 5), np.uint8)

    for color, ranges in COLOR_RANGES.items():

        color_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

        # Create a mask for each range of the color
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

        # Remove noise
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

        # Add the color mask to the combined mask
        total_mask = cv2.bitwise_or(
            total_mask,
            color_mask
        )

        # Find contours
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

        # Calculate marker center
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

    # Apply the mask to the original image
    # Original colors are preserved over a black background
    color_image = cv2.bitwise_and(
        frame,
        frame,
        mask=total_mask
    )

    return detections, color_image


# Main loop
while True:

    success, frame = camera.read()

    if not success:
        print("No se ha podido recibir la imagen.")
        break

    current_time = time.time()

    # Detect the four colors
    detections, color_image = detect_colors(frame)

    # Initial 3-second countdown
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

    # Detect the marker that is highest in the image
    if started:

        candidates = []

        for color, center in detections.items():

            if center is not None:

                cx, cy = center

                candidates.append((cy, color, cx))

        if candidates:

            # The smallest Y value corresponds to the highest marker
            candidates.sort(key=lambda x: x[0])

            cy, detected_color, cx = candidates[0]

            # Draw a circle on the detected marker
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

    # Check the password
    if started and not finished:

        # Wait before accepting another color
        if current_time - last_detection_time >= BLOCK_TIME:

            if detected_color is not None:

                if detected_color != current_color:

                    current_color = detected_color
                    color_start_time = current_time

                else:

                    color_time = current_time - color_start_time

                    # Check that the color has remained stable for 1.5 seconds
                    if color_time >= STABLE_TIME:

                        print("Color detectado:", detected_color)

                        expected_color = PASSWORD[password_index]

                        if detected_color == expected_color:

                            password_index += 1
                            last_detection_time = current_time

                            if password_index == len(PASSWORD):

                                print("¡CONTRASEÑA CORRECTA!")
                                finished = True
                                break

                            else:

                                print("Correcto. Ya puedes poner el siguiente.")

                                current_color = None
                                color_start_time = None

                        else:

                            print("¡CONTRASEÑA INCORRECTA!")
                            finished = True
                            break

            else:

                # Reset stability if no marker is detected
                current_color = None
                color_start_time = None

    # Display both windows
    cv2.imshow("Camara", frame)
    cv2.imshow("Colores detectados", color_image)

    # Exit by pressing Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Release camera and close windows
camera.release()
cv2.destroyAllWindows()