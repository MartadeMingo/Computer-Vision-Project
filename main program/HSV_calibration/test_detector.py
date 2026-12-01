
import cv2
from detector_hsv import detect_markers, draw_markers

camera = cv2.VideoCapture(0)

while True:
    ok, frame = camera.read()

    if not ok:
        break

    centers, masks = detect_markers(frame)
    draw_markers(frame, centers)

    cv2.imshow("Camara", frame)
    cv2.imshow("Rosa", masks["rosa"])
    cv2.imshow("Azul", masks["azul"])
    cv2.imshow("Amarillo", masks["amarillo"])
    cv2.imshow("Morado", masks["morado"])

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
