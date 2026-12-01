# proyectoComputerVision

El proyecto implementa unos ejercicios de entrenamiento de la precisión en la conducción. Una cámara enfoca el volante y la aplicación va interpretando sus giros en tiempo real. Está desarrollado en Python con OpenCV, utilizando únicamente visión por ordenador clásica, para la asignatura Visión por Ordenador I (3º Ingeniería Matemática e IA, ICAI).

Autoras: Telma Contreras Sáenz y Marta de Mingo Sanz.

# Objetivo

Entrenar la precisión de giro. En cada ronda, el jugador debe girar el volante hasta superponer sus marcas con las referencias que aparecen en pantalla. La diferencia entre el ángulo solicitado y el realizado permite medir cuánto le ha faltado para alcanzar el objetivo o cuánto se ha pasado.

Como ampliación, el mismo giro sirve para controlar un coche en un circuito virtual.

# Materiales

- Webcam o cámara de móvil.
- Volante de cartón con dos marcas de colores diferentes (rosa y morado), situadas en lados opuestos.
- Cuatro marcadores de colores (azul, amarillo, rosa y morado) para la contraseña visual.
- Iluminación uniforme y un fondo sin colores parecidos a los de las marcas.

# Funcionamiento

0. **Calibración de los colores**

   Al arrancar, el programa pide calibrar los cuatro colores. Para cada uno se congela la imagen, se hace clic sobre el marcador y se calcula el rango HSV a partir de los percentiles 5 y 95 de un entorno de 21x21 píxeles, con un pequeño margen. Después se pueden afinar los rangos con deslizadores, viendo la máscara en directo. De esta forma el sistema se adapta a la iluminación y a la cámara de cada sesión.

1. **Acceso mediante una secuencia de colores**

   Tras elegir el modo en el menú, el jugador debe mostrar a la cámara una secuencia de cuatro marcadores en un orden concreto. Esta contraseña sirve para permitir el acceso al juego y también para comprobar que la cámara distingue bien los colores antes de empezar.

   | Modo | Contraseña |
   |------|------------|
   | Entrenamiento | azul, amarillo, rosa, morado |
   | Carrera | rosa, morado, amarillo, azul |

   El decodificador funciona de la siguiente forma:
   - Hay una cuenta atrás inicial de 3 s antes de empezar a leer.
   - Se toma como marcador activo el que aparece más arriba en la imagen.
   - Un color solo se registra si se mantiene estable durante 1,5 s.
   - Tras cada acierto hay un bloqueo de 1 s, para que un mismo marcador no se registre varias veces seguidas.
   - Si el color registrado no es el esperado, la secuencia se descarta y se vuelve al menú. La tecla Q cancela el proceso.

2. **Modo entrenamiento**

   Con el volante recto, el jugador pulsa ESPACIO para fijar la posición de referencia. A continuación, la pantalla va mostrando las posiciones objetivo junto con las marcas detectadas. El sistema localiza el centro de cada marca y estima el giro a partir de la orientación de la línea que las une, comparada con la de referencia. Hay 12 rondas, con ángulos objetivo de 15, -15, 30, -30, 0, 45, 20, -45, -20, 60, -60 y 0 grados (positivo hacia la derecha en pantalla).

   En cada ronda se dibuja un aro por marca, que indica dónde quedaría esa marca si el volante girase el ángulo pedido alrededor de su centro. El radio del aro es el 6 % de la distancia entre marcas. La ronda se completa cuando ambas marcas permanecen dentro de su aro durante 0,6 s seguidos; si alguna sale, el temporizador se reinicia. En pantalla se muestra también el giro actual en grados.

   Teclas: ESPACIO (fijar referencia), R (reiniciar), ENTER (continuar al terminar), Q o ESC (salir).

3. **Modo avanzado de conducción**

   El giro del volante controla un coche en un circuito virtual. Hay cuatro circuitos (fácil, intermedio, difícil y experto), cada uno con su velocidad, tamaño de coche y posición de salida. Con el volante recto se pulsa C para calibrarlo y, a partir de ahí, el coche avanza a velocidad constante y el giro modifica su dirección. Si solo se detecta una de las dos marcas, el giro se estima con esa marca y el centro del volante, de modo que una oclusión momentánea no hace perder el control.

   Una colisión con la zona verde del circuito devuelve el coche a la salida tras 1,5 s. La meta se detecta al cruzar la línea roja, y en pantalla se muestran el tiempo y las vueltas. La imagen de la cámara aparece en una ventana que se puede arrastrar sobre el juego.

   Teclas: C (calibrar el volante), ESC (salir). El botón "<" de la pantalla vuelve a la selección de circuito.

# Metodología

## Secuencia de transformación de la imagen

Para cada marca, el fotograma sigue estos pasos:

1. Imagen BGR de la cámara.
2. Suavizado gaussiano 5x5.
3. Conversión a HSV.
4. Máscara binaria con `cv2.inRange` y el rango calibrado.
5. Apertura morfológica (elimina ruido) y cierre (rellena huecos).
6. Búsqueda de contornos externos y descarte de los de área inferior al mínimo.
7. Centroide del contorno mayor mediante momentos de imagen.

El ángulo del volante se obtiene con atan2 sobre la recta que une las dos marcas, restando el ángulo de referencia y normalizando el resultado al intervalo (-180, 180].

## Parámetros principales

| Parámetro | Valor | Módulo | Explicación |
|-----------|-------|--------|-------------|
| TIEMPO_ESPERA | 3 s | contraseña | Cuenta atrás inicial antes de empezar a leer la secuencia. |
| TIEMPO_ESTABLE | 1,5 s | contraseña | Tiempo que un color debe mantenerse como marcador activo para registrarse. |
| TIEMPO_BLOQUEO | 1 s | contraseña | Pausa tras cada acierto, para no registrar varias veces el mismo marcador. |
| AREA_MINIMA | 300 px² | contraseña | Área mínima de un contorno para considerarlo marcador. |
| AREA_MIN | 150 px² | detector HSV (entrenamiento) | Área mínima de un contorno para considerarlo marca. |
| TIEMPO_ACIERTO | 0,6 s | entrenamiento | Tiempo que ambas marcas deben permanecer dentro de sus aros para superar la ronda. |
| radio_aro | 6 % de la distancia entre marcas (mínimo 8 px) | entrenamiento | Margen de acierto: radio del aro objetivo de cada marca. |
| ANGULOS_OBJETIVO | 15, -15, 30, -30, 0, 45, 20, -45, -20, 60, -60, 0 | entrenamiento | Ángulos pedidos en cada ronda (positivo hacia la derecha en pantalla). |
| MIN_AREA | 300 px² | carrera | Área mínima de un contorno para considerarlo marcador. |
| TURN_GAIN | 0,8 | carrera | Ganancia de giro: relaciona el ángulo del volante con la velocidad de giro del coche. |
| ZOOM | 1,5 | carrera | Factor de ampliación de la vista del circuito alrededor del coche. |
| NUM_VUELTAS | 1 | carrera | Vueltas necesarias para completar el circuito. |

### Parámetros de cada circuito

CIRCUIT_SETTINGS define la velocidad y la escala del coche, y START_POSITIONS la salida (posición en píxeles del mapa y ángulo inicial en grados).

| Circuito | Dificultad | speed (px/s) | car_scale | Tamaño del coche (px) | Salida x, y | Ángulo inicial |
|----------|------------|----------------|-------------|-----------------------|-----------------|----------------|
| 1 | Fácil | 180 | 1,5 | 90 x 54 | 480, 880 | 0° |
| 2 | Intermedio | 100 | 0,8 | 48 x 28 | 185, 430 | 120° |
| 3 | Difícil | 125 | 0,8 | 48 x 28 | 290, 385 | 120° |
| 4 | Experto | 110 | 1,5 | 90 x 54 | 450, 474 | 50° |

El tamaño del coche es el de la imagen base (CAR_BASE_WIDTH x CAR_BASE_HEIGHT = 60 x 36 px) multiplicado por car_scale. En los circuitos 2 y 3 la escala se define como ZOOM - (ZOOM - 0.8), que equivale a 0,8.

# Tasa de refresco (FPS)

El sistema muestra en pantalla la tasa de fotogramas a la que se ejecuta, para comprobar que la aplicación funciona en tiempo real. El contador está implementado en la clase ContadorFPS (fps.py) y se utiliza en el bucle principal de la contraseña, del modo entrenamiento y del modo carrera.

En cada iteración del bucle se mide el tiempo transcurrido desde la anterior con time.perf_counter() y se calcula su inversa. Para que el valor mostrado no parpadee, se aplica una media móvil exponencial:

fps = 0.9 * fps_anterior + 0.1 * (1 / dt)

El valor se dibuja sobre el fotograma justo antes de cv2.imshow, de modo que queda incrustado en las imágenes y aparece también en el vídeo de demostración. En la contraseña y en el entrenamiento se coloca en la esquina superior derecha, y en la carrera en la esquina inferior derecha, para no tapar el botón de volver.

El contador mide los fotogramas por segundo del bucle principal, no los de la cámara. En el modo carrera la cámara se lee en un hilo independiente, por lo que el valor refleja cuántas veces por segundo se redibuja el juego.


# Limitaciones

- La detección depende de la iluminación, de ahí que los rangos HSV se calibren en cada sesión.
- Colores parecidos entre marcas, o elementos del fondo con esos colores, pueden producir falsas detecciones.
- El ángulo se calcula en 2D, por lo que el volante debe mantenerse aproximadamente paralelo a la cámara.
- En la contraseña se lee el marcador más alto de la imagen, así que los marcadores deben mostrarse de uno en uno.


# Bibliografía

- Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools.
- Documentación de OpenCV: https://docs.opencv.org/
- Material de la asignatura Visión por Ordenador I (ICAI).
