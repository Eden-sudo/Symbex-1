# Resultados: todos los benchmarks en un solo lugar

*[Read in English](../en/results.md)*

Cada benchmark compara una red SYMBEX binaria contra INT8 en el mismo chip y con la misma arquitectura.

**Totalmente binaria y mixta.** Una red *totalmente binaria* tiene pesos de 1 bit y activaciones de 1 bit en todas las capas; solo la entrada cruda conserva sus bytes (un termómetro de bits en las imágenes, o los bytes que lee una primera capa ±1 en las redes densas y 1D), y los puntajes de clase son enteros. Una red *mixta* conserva pesos int8 en la primera capa, en el clasificador o en ambos. Las redes mixtas son más precisas (ResNet-8: +5.4 puntos) y a veces más rápidas, pero todas las tablas de esta página muestran la red totalmente binaria como línea base; una red mixta aparece solo en su propia fila, etiquetada.
El lado INT8 es el modelo oficial de TensorFlow Lite Micro o, donde no existe un modelo oficial, la misma red entrenada con la misma receta. Todas las reglas provienen de la [metodología](methodology.md):

- los resultados son la media de 3 semillas (42, 43, 44) para ambos métodos, excepto el modelo MLPerf Tiny publicado (un solo modelo);
- cada elección se hace en un conjunto de validación, y el conjunto de test se usa una vez;
- los pesos están en flash a menos que la tabla lo indique;
- en cada placa, el chip da **el mismo resultado que la simulación entera en 100 % de las entradas comprobadas** (el conjunto de validación).

**Qué significa INT8 aquí.** El lado INT8 es el camino de despliegue que casi todos usan: TensorFlow Lite Micro con los kernels optimizados del proveedor (ESP-NN de Espressif en los ESP32, CMSIS-NN de Arm en los Cortex-M33 de Pico 2). No es el INT8 más rápido posible: en el ESP32-S3, ESP-DL de Espressif es más rápido que el motor estándar de SYMBEX, y el motor vertical de SYMBEX supera a ESP-DL; [¿Qué tan rápido podría ser INT8?](#qué-tan-rápido-podría-ser-int8) mide ambos. La energía por inferencia se mide en las dos placas ESP32 ([Energía por inferencia](#energía-por-inferencia)).

Esta página da el resumen de cada benchmark. Los detalles, los comandos y los archivos de resultados están en el README de cada benchmark.

## Velocidad, flash y RAM

Los números a continuación se midieron en diciembre de 2026 con las librerías actuales en ambos lados: `lib_symbex` y TensorFlow Lite Micro con ESP-NN 1.6.0 (esp-tflite-micro 1.4.1; la 1.4.4, probada en ResNet-8, cambia el tiempo menos de 1 %) y ESP-DL 3.3. ESP-NN 1.6.0 hizo que INT8 fuera mucho más rápido en los ESP32 que los números de octubre (ResNet-8 en el ESP32 clásico: 717.8 → 120.1 ms), por lo que las aceleraciones son más pequeñas que en las primeras versiones de esta página, y son las que se mantienen hoy.

Cada ejecución en un solo núcleo, a 240 MHz en ambos ESP32 y 150 MHz en el Pico 2. SYMBEX e INT8 siempre tienen sus pesos en el mismo lugar: flash, a menos que la fila diga RAM. En el ESP32-S3, la fila de SYMBEX es su motor exacto más rápido: el motor vertical (el propio del S3, [El motor vertical](vertical.md)) para las redes convolucionales, el motor estándar para el MLP.

| Benchmark | Chip | Pesos en | Latencia, SYMBEX / INT8 | Aceleración | Flash, SYMBEX / INT8 | RAM, SYMBEX / INT8 |
|---|---|---|---|---|---|---|
| ResNet-8 ¹, motor vertical | ESP32-S3 | flash | 10.36 / 31.28 ms | **3.0×** | 24.3 / 96.2 KB | 62.6 / 102.2 KB |
| ResNet-8 ¹, motor vertical preparado ² | ESP32-S3 | flash | 6.44 / 31.28 ms | **4.9×** | 24.3 / 96.2 KB | 238.0 / 102.2 KB |
| ResNet-8 ¹, motor estándar | ESP32-S3 | flash | 39.19 / 31.28 ms | 0.80× (TFLite más rápido) | 24.3 / 96.2 KB | 14.8 / 102.2 KB |
| ResNet-8 ¹, motor vertical compacto ² | ESP32 | flash | 44.94 / 120.14 ms | **2.67×** | 24.3 / 96.2 KB | 214.6 / 75.1 KB ³ |
| ResNet-8 ¹, motor estándar | ESP32 | flash | 63.25 / 120.14 ms | **1.90×** | 24.3 / 96.2 KB | 78.6 / 75.1 KB ³ |
| *ResNet-8, mixta ¹*, motor vertical | ESP32-S3 | flash | 9.69 / 31.28 ms | **3.2×** | 29.0 / 96.2 KB | 54.2 / 102.2 KB |
| *ResNet-8, mixta ¹*, motor vertical compacto ² | ESP32 | flash | 48.61 / 120.14 ms | **2.47×** | 29.0 / 96.2 KB | 199.9 / 75.1 KB ³ |
| FOMO detección de personas (32-32-128), motor vertical | ESP32-S3 | flash | 49.45 / 126.58 ms | **2.56×** | 41.2 / 237.1 KB | 206 / 229 KB |
| FOMO detección de personas, motor estándar | ESP32-S3 | flash | 126.35 / 126.58 ms | 1.00× (empate) | 41.2 / 237.1 KB | 79 / 229 KB |
| FOMO detección de personas | ESP32 | flash | 226.32 ms / no cabe | **solo corre SYMBEX** | 41.2 / 237.1 KB | 143 KB ³ / no cabe |
| MLP (Fashion-MNIST, 784-128-512-10) | ESP32-S3 | flash | 0.279 / 11.45 ms | **41×** | 27.3 / 187.0 KB | 4.7 / 6.7 KB |
| MLP (Fashion-MNIST, 784-128-512-10) | ESP32-S3 | **RAM** | 0.273 / 0.375 ms | **1.37×** | 27.3 / 187.0 KB | 32.0 / 194 KB (con los pesos) |
| MLP (Fashion-MNIST, 784-128-512-10) | ESP32 | flash | 3.41 / 31.10 ms | **9.1×** | 27.3 / 187.0 KB | 4.4 / 6.7 KB |
| Reconocimiento de actividad (1D), 4 redes, motor vertical | ESP32-S3 | flash | 0.34-1.69 / 0.66-7.04 ms | **1.9-4.6×** | 0.7-5.6 / 7.3-42.5 KB | 10.2-22.6 / 2.9-26.0 KB |
| Reconocimiento de actividad (1D), 4 redes | ESP32 | flash | 0.55-8.43 / 1.33-18.38 ms | **1.8-2.4×** | 0.7-5.6 / 7.3-42.5 KB | 3.3-7.4 / 10.9-25.9 KB |
| Reconocimiento de actividad (1D), 4 redes | Pico 2, Cortex-M33 (CMSIS-NN) | flash | 0.82-11.61 / 2.71-78.04 ms | **3.3-7.9×** | 0.7-5.6 / 7.3-42.5 KB | ver el benchmark |
| Latidos de ECG (1D), 3 redes, motor vertical | ESP32-S3 | flash | 0.88-4.09 / 3.09-21.45 ms | **3.5-5.2×** | 1.3-10.1 / 11.4-68.6 KB | 14.7-28.8 / 8.7-45.9 KB |
| Latidos de ECG (1D), 3 redes | ESP32 | flash | 3.14-23.81 / 4.63-53.03 ms | **1.5-2.2×** | 1.3-10.1 / 11.4-68.6 KB | 6.8-10.5 / 23.2-41.2 KB |
| Latidos de ECG (1D), 3 redes | Pico 2, Cortex-M33 (CMSIS-NN) | flash ⁴ | 5.71-30.36 / 11.66-383.44 ms | **2.0-3.0×** ⁴ | 1.3-10.1 / 11.4-68.6 KB | ver el benchmark |

- **Flash** es todo el modelo: pesos, umbrales y escalas para SYMBEX, el archivo `.tflite` para INT8.
- **RAM** es lo que el modelo usa mientras se ejecuta. Para SYMBEX, eso son los búferes, la entrada y la pila, medidos en el chip. Para INT8, es la arena de TFLite Micro, que también almacena la entrada.
- Las filas 1D son rangos desde la red más pequeña hasta la más grande: las cuatro de Daghero para el reconocimiento de actividad, las tres (s / m / l) del benchmark de ECG. El rango de aceleración es por red, por lo que sus extremos no necesitan ser la relación de los rangos de latencia.
- ¹ ResNet-8 totalmente binaria: entrada en termómetro, todas las capas binarias, Adam; 71.28 ± 0.81 % en el conjunto de test contra 86.97 % del modelo INT8 de MLPerf Tiny. Sus filas del S3 se midieron en noviembre de 2026 (3 semillas) y se comprobaron de nuevo el 15 de diciembre (semilla 42, dentro del 3 %); sus filas del ESP32, el 15 de diciembre (3 semillas). Mixta: la receta actual, una primera capa int8 en los píxeles, Bop para los pesos binarios y un clasificador int8 con pooling (la opción `--variant int8stem_pool2` del CDT), 76.68 ± 0.34 % ([el benchmark](../../benchmarks/conv2d/cnn_cifar_resnet8/README.md)).
- ² Compacto y preparado son modos opcionales del motor vertical: construyen listas (compacto) o listas y umbrales (preparado) en RAM cuando se carga el modelo, intercambiando RAM por velocidad. En el S3, compacto ejecuta la ResNet-8 totalmente binaria en 7.70 ms (150.8 KB). En el ESP32 clásico, el motor vertical predeterminado toma 50.47 ms (126.4 KB); preparado no cabe en su RAM de datos. La red mixta: S3 compacto 7.10 ms (137.9 KB), preparado 6.01 ms (216.9 KB), una compilación de poca RAM (`-DSYMBEX_BOOL_VERTICAL_LOW_RAM`) 10.46 ms con 45.8 KB; ESP32 vertical 54.55 ms (116.2 KB).
- ³ En el ESP32 clásico, SYMBEX cuenta bits con una tabla de 64 KB en RAM, el método más rápido ahí.
- ⁴ En el Pico 2, el modelo de ECG grande de 68.6 KB de TFLite no cabe en la caché de flash de 16 KB del chip: en flash se ejecuta en 383 ms (12.6×); con ambos modelos en RAM, 29.60 contra 89.52 ms (3.0×), que es el número justo. En el M33, SYMBEX agrega su tabla de 64 KB de conteo de bits. El lado INT8 del Pico 2 es TFLite Micro con CMSIS-NN, construido en noviembre de 2026.
- Las capas densas también tienen un motor vertical, todavía un experimento fuera de `lib_symbex`: ejecuta el MLP en el S3 en 0.153 ms con los pesos en flash o en RAM (75× / 2.45× más rápido que TFLite;
  [el benchmark](../../benchmarks/mlp/mlp_fashion/README.md)).

Los gráficos (dibujados por `python tools/dev/docs_charts.py` a partir de los archivos de resultados) usan estos números de diciembre de 2026; el gráfico de precisión contra latencia del MLP todavía traza el estudio de bajos bits de octubre de 2026 (división de validación).

La diferencia depende del chip y de qué tan bien lo aprovecha INT8. En el ESP32 clásico, sin SIMD, contar bits es más barato que la multiplicación-acumulación de 8 bits, y SYMBEX es 1.5-9.1× más rápido. El ESP32-S3 tiene una unidad SIMD (PIE) que acelera INT8: allí, el motor estándar de SYMBEX empata con TFLite Micro en FOMO y pierde en ResNet-8 (0.80×), y el motor vertical propio del S3, que cuenta 128 ventanas a la vez en los registros de 128 bits de PIE, es lo que hace que SYMBEX sea 1.9-5.2× más rápido en todas las redes convolucionales, 1D y 2D (totalmente binarias), y más rápido que el ESP-DL de Espressif también (ver [¿Qué tan rápido podría ser INT8?](#qué-tan-rápido-podría-ser-int8)). [Cómo funciona](how-it-works.md) explica por qué contar bits es más barato.

## Cómo se mide

- **Reloj.** El firmware fija el reloj en sus configuraciones de compilación: 240 MHz en el ESP32 y el ESP32-S3
  (`CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240`), 150 MHz en el Pico 2, 16 MHz en el Arduino Uno. Nadie mide los MHz; son la
  configuración con la que se compilan ambos lados.
- **Tiempo.** El firmware lee el temporizador de microsegundos del chip (`esp_timer_get_time()`, `micros()` en el Uno)
  justo antes y justo después de una inferencia. Cada entrada se mide por separado, y se informa la mediana de todas las
  entradas (1,000 entradas en la mayoría de las ejecuciones). Un solo núcleo, nada más corriendo.
- **Misma compilación para ambos lados.** El firmware SYMBEX y TFLite usan las mismas configuraciones de ESP-IDF:
  optimizado para velocidad (`CONFIG_COMPILER_OPTIMIZATION_PERF`), el mismo reloj y el mismo protocolo serie.
- **Exactitud.** Cada salida de SYMBEX se verifica contra la simulación en entero en el PC. Cada salida de TFLite se
  verifica contra el intérprete de TFLite en el PC.

## ¿Qué tan rápido podría ser INT8?

El lado INT8 es el camino de despliegue oficial, ya optimizado: TensorFlow Lite Micro de Espressif (`esp-tflite-micro`) con los kernels ESP-NN de Espressif activados (`CONFIG_NN_OPTIMIZED`). En el ESP32-S3, esos kernels utilizan la unidad SIMD PIE. La arena se dimensiona según lo que cada modelo necesita.

Donde INT8 aún podría ser más rápido, y lo que se midió:

| Opción | Lo que sabemos |
|---|---|
| ESP-DL (la otra librería de Espressif, afinada para el S3) | **Medido en cada benchmark** (diciembre de 2026, ESP-DL 3.3, modelos cuantizados con `esp-ppq`, pesos en flash; la tabla a continuación). En el S3 es el INT8 más rápido, más rápido que TFLite Micro en las redes convolucionales; el motor vertical de SYMBEX lo supera en todas. |
| Llamar a ESP-NN directamente, sin el intérprete de TFLite | **Medido** en el MLP 784-128-512-10 en el S3 con los pesos en RAM: 0.255 ms en lugar de 0.375 ms de TFLite. El motor estándar de SYMBEX toma 0.273 ms (ESP-NN 1.07× más rápido), el motor vertical denso (un experimento) 0.153 ms (1.67× más rápido que ESP-NN) ([mlp_fashion](../../benchmarks/mlp/mlp_fashion/README.md)). |
| Pesos en RAM | **Medido** para la comparación principal donde el modelo cabe. En flash, INT8 lee 8× más bytes a través de la caché de flash; RAM los elimina si el chip tiene espacio. ResNet-8 en el S3: TFLite 26.53 ms en RAM, SYMBEX estándar 32.32 ms (red mixta). |
| CMSIS-NN en el Cortex-M33 del Pico 2 | **Medido** (TFLite Micro con los kernels CMSIS-NN de Arm, DSP activado, noviembre de 2026). No alcanza a SYMBEX: ResNet-8 453.0 ms en flash y 211.4 ms con el modelo en RAM, contra 74.49 ms de SYMBEX totalmente binario (mixta: 67.77 ms, 59.12 ms con el modo vertical preparado); MLP 784-128-512-10 31.35 / 2.90 ms contra 4.56 / 1.52 ms (6.9× / 1.9×). |

**SYMBEX contra ESP-DL**, pesos en flash, 3 semillas a menos que se indique (los modelos ResNet-8 y MLP de ESP-DL son uno cada uno: cuantizan una red FP32):

| Modelo | Chip | ESP-DL | SYMBEX, motor más rápido exacto | TFLite Micro | SYMBEX vs. ESP-DL |
|---|---|---|---|---|---|
| ResNet-8, totalmente binaria | ESP32-S3 | 14.94 ms (70.6 KB de RAM) | **10.36 ms** vertical (62.6 KB); **6.44 ms** preparado (238.0 KB); 39.19 ms estándar | 31.28 ms | SYMBEX **1.44×**; **2.32×** preparado; estándar: ESP-DL 2.6× más rápido |
| ResNet-8, totalmente binaria | ESP32 | 692.71 ms | **44.94 ms** vertical compacto | 120.14 ms | SYMBEX **15.4×** |
| *ResNet-8, mixta* | ESP32-S3 | 14.94 ms | 9.69 ms vertical; 6.01 ms preparado | 31.28 ms | SYMBEX 1.54×; 2.49× preparado |
| FOMO persona | ESP32-S3 | 60.35 ms (214 KB) | **49.45 ms** vertical (206 KB) | 126.58 ms | SYMBEX **1.22×** |
| FOMO persona | ESP32 | no cabe | **226.32 ms** | no cabe | solo corre SYMBEX |
| MLP 784-128-512-10 | ESP32-S3 | 11.33 ms | **0.279 ms** estándar | 11.45 ms | SYMBEX **41×** |
| MLP 784-128-512-10, pesos en RAM | ESP32-S3 | **0.251 ms** (173 KB) | 0.273 ms estándar (32 KB); 0.153 ms vertical denso (experimento) | 0.375 ms | ESP-DL 1.09× más rápido que estándar; el experimento 1.64× más rápido que ESP-DL |
| MLP 784-128-512-10 | ESP32 | 26.28 ms | **3.41 ms** | 31.10 ms | SYMBEX **7.7×** |
| Reconocimiento de actividad, 4 redes | ESP32-S3 | 1.69-3.13 ms | **0.34-1.69 ms** vertical | 0.66-7.04 ms | SYMBEX **1.7-4.9×** |
| Reconocimiento de actividad, 4 redes | ESP32 | 2.89-113.58 ms | **0.55-8.43 ms** | 1.33-18.38 ms | SYMBEX **5.2-13.6×** |
| Latidos de ECG, 3 redes | ESP32-S3 | 1.81-7.81 ms | **0.88-4.09 ms** vertical | 3.09-21.45 ms | SYMBEX **1.12-4.0×** |
| Latidos de ECG, 3 redes | ESP32 | 26.67-402.17 ms | **3.14-23.81 ms** | 4.63-53.03 ms | SYMBEX **8.5-16.9×** |

ESP-DL es el INT8 más rápido en el S3 (2.1× más rápido que TFLite Micro en ResNet-8, 2.1× en FOMO) y el más lento en el ESP32 clásico, donde sus kernels no tienen SIMD para usar. La precisión de sus modelos es la de INT8 (ResNet-8 86.52 %, FOMO F1 30.11 ± 0.28 %). Así que los números principales comparan SYMBEX con el camino INT8 que casi todos despliegan, y esta tabla con el INT8 más rápido que encontramos: en el S3 SYMBEX necesita su motor vertical para superarlo (su motor estándar no lo hace), y con los pesos del MLP en RAM ESP-DL sigue siendo 1.09× más rápido que el motor estándar.

## Precisión: dónde cuesta lo binario

Los pesos y las activaciones binarios cuestan precisión. Cuánto depende de la tarea (conjunto de test, 3 semillas, media ± desviación estándar de la muestra):

| Benchmark | SYMBEX | INT8 (misma red) | Diferencia |
|---|---|---|---|
| Detección de personas FOMO, F1 | 30.17 ± 0.56 % | 30.22 ± 0.71 % (TFLite); FP32 30.34 ± 0.45 % | ninguna: empate |
| Latidos de ECG, precisión balanceada en pacientes no vistos, 3 redes | 67.0-75.0 % | 70.9-72.4 % | empate dentro de una desviación estándar (4-11 puntos) |
| Dígitos en un Arduino Uno (entrada de 1 bit) | 94.5 ± 1.3 % | FP32 en la misma entrada: 94.4 % | binarizar la red no cuesta nada |
| MLP, Fashion-MNIST (784-128-512-10) | 87.51 ± 0.18 % | 89.97 ± 0.04 % (QAT); 88.60 % (TFLite, post-entrenamiento) | −1.1 a −2.5 puntos |
| ResNet-8, CIFAR-10 | 71.28 ± 0.81 % totalmente binaria; mixta ¹ 76.68 ± 0.34 % | 86.97 % (MLPerf Tiny) | −15.7 puntos (mixta −10.3) |
| Reconocimiento de actividad, 4 redes | 32.7-58.8 % | 56.1-67.9 % (TFLite) | alrededor de −9 puntos en las tres redes grandes, −23 en la más pequeña |

La detección, los latidos de ECG y las tareas pequeñas con una entrada binaria binarizan bien. Las clases que solo difieren en detalles finos, como las diez de CIFAR-10, pierden más. Con una entrada de un byte, como un acelerómetro, una primera capa int8 cuesta aproximadamente lo mismo que una binaria y es más precisa en las redes pequeñas (ver el benchmark 1D).

## Los benchmarks

Cada benchmark tiene una carpeta `reference/` con un modelo listo (semilla 42), su modelo INT8 y los comandos para medir ambos en una placa sin entrenamiento ([Metodología](methodology.md)). Cada README de benchmark comienza con una tabla de diciembre de 2026 de todos los métodos (FP32, INT8, INT4, INT2, binario, ESP-DL) en las librerías actuales.

### ResNet-8 en CIFAR-10: contra el modelo oficial de MLPerf Tiny

[`benchmarks/conv2d/cnn_cifar_resnet8`](../../benchmarks/conv2d/cnn_cifar_resnet8/README.md)

- La arquitectura es la misma que la ResNet-8 INT8 oficial de MLPerf Tiny, medido con TFLite Micro en las mismas placas.
- **Precisión:** la red totalmente binaria alcanza 71.28 ± 0.81 % contra 86.97 % del modelo INT8 de MLPerf: 15.7 puntos. La red mixta (primera capa int8 + Bop + clasificador int8 con pooling, el resto binario; en el CDT) alcanza 76.68 ± 0.34 %, 10.3 puntos por debajo.
- **ESP32-S3 (totalmente binaria):** motor vertical 10.36 ms con 62.6 KB de RAM, 3.0× más rápido que TFLite Micro (31.28 ms) y 1.44× más rápido que ESP-DL (14.94 ms); modo preparado 6.44 ms (4.9× / 2.32×, 238.0 KB). El motor estándar (39.19 ms, 14.8 KB de RAM) es más lento que TFLite Micro (0.80×). Mixta: vertical 9.69 ms, preparado 6.01 ms.
- **ESP32 (totalmente binaria):** motor vertical compacto 44.94 ms, 2.67× más rápido que TFLite Micro (120.14 ms) y 15.4× más rápido que ESP-DL. Mixta: 48.61 ms.
- **Pico 2 (totalmente binaria):** M33 74.49 ms contra 453.0 ms de CMSIS-NN (6.1×); Hazard3 56.08 ms contra 5702 ms de los kernels de referencia. Mixta: M33 67.77 ms, Hazard3 57.93 ms.
- **Memoria:** 24.3 KB de pesos totalmente binaria (29.0 KB mixta) contra 96.2 KB.
- **Exacto:** 100 % igual a la simulación entera en cada placa, cada semilla y cada motor.
- Listo para usar en [`reference/`](../../benchmarks/conv2d/cnn_cifar_resnet8/reference/README.md).

### Detección de personas FOMO en Pascal VOC

[`benchmarks/conv2d/fomo_voc_person`](../../benchmarks/conv2d/fomo_voc_person/README.md)

- La comparación es el mismo detector, entrenado de la misma manera, contra su versión INT8.
- **Detección: empate.** F1 30.17 ± 0.56 % binario, 30.22 ± 0.71 % INT8 TFLite, 30.34 ± 0.45 % FP32.
- **ESP32-S3:** motor vertical 49.45 ms, 2.56× más rápido que TFLite Micro (126.58 ms) y 1.22× más rápido que ESP-DL
  (60.35 ms), con 206 KB de RAM; el motor estándar (126.35 ms, 79 KB) empata con TFLite Micro.
- **Flash:** 41.2 KB contra 237.1 KB (5.7× menos).
- **ESP32 clásico:** el detector binario se ejecuta en 226.32 ms; INT8 TFLite, ESP-DL y los enteros de bajo bit no caben.
- **Pico 2 (división anterior):** 338.5 ms en Hazard3 y 416.4 ms en el M33.

### MLP en Fashion-MNIST: binario contra INT8, INT4 e INT2

[`benchmarks/mlp/mlp_fashion`](../../benchmarks/mlp/mlp_fashion/README.md)

- **Dimensionada para binario** (784-128-512-10): 0.279 ms en el ESP32-S3 con los pesos en flash contra 11.45 ms para TFLite INT8 de la misma red (41×), 27 KB de flash y 4.7 KB de RAM. El motor vertical denso (un experimento) lo ejecuta en 0.153 ms (75×).
- **Precisión:** 87.51 ± 0.18 % contra 89.97 ± 0.04 % para INT8 QAT y 88.60 % para INT8 post-entrenamiento de TFLite.
- **Precisión por byte:** los enteros de bajo bit ganan. INT2 QAT es 1.0-1.6 puntos más preciso que un modelo binario de aproximadamente el mismo tamaño.
- **Velocidad y memoria:** SYMBEX gana. El ancho funciona mejor cuando la primera capa es estrecha y las capas binarias son anchas.

### Dígitos en un Arduino Uno: binario de principio a fin

[`benchmarks/mlp/mlp_digits`](../../benchmarks/mlp/mlp_digits/README.md)

- La entrada, los pesos y las activaciones son todos de 1 bit.
- **Arduino Uno:** 94.5 % en dígitos manuscritos en 5.34 ms, con 0.21 KB de RAM y 3.4 KB de flash.
- **La misma red** se ejecuta en 0.068 ms en el ESP32-S3, 0.129 ms en el ESP32 y 0.266-0.278 ms en el Pico 2
  (librería de diciembre de 2026).

### Reconocimiento de actividad con convoluciones 1D: contra ultracompactBNN e INT8

[`benchmarks/conv1d/har_ultracompact`](../../benchmarks/conv1d/har_ultracompact/README.md)

- **Contra ultracompactBNN** (Daghero et al. 2021), en su propio entorno: su procesador (RI5CY en GVSoC), sus cuatro redes y su código sin cambios. SYMBEX necesita **1.07-1.37× menos instrucciones**, y ambos son exactos.
- **Contra TFLite INT8** en las placas: 1.8-2.4× más rápido en el ESP32, 1.9-4.6× en el ESP32-S3 (motor vertical, que también supera a ESP-DL), 3.3-7.9× en el Cortex-M33 del Pico 2, con 6.5-10× menos flash.
- **Precisión:** INT8 es más preciso: alrededor de 9 puntos en las tres redes grandes, 23 en la más pequeña.
- **Dónde deja de pagar ser completamente binario (una hipótesis de trabajo):** con una entrada de 8 bits, una primera capa int8 cuesta aproximadamente lo mismo que la binaria y es más precisa en las dos redes pequeñas.

### Latidos de arritmia en ECG con convoluciones 1D: MIT-BIH entre pacientes

[`benchmarks/conv1d/ecg_mitbih`](../../benchmarks/conv1d/ecg_mitbih/README.md)

- **Empata con INT8 en pacientes nunca vistos en el entrenamiento** (clases AAMI N / S / V / F, división DS1 / DS2 de Chazal, 3
  semillas): precisión balanceada 67.0 / 71.2 / 75.0 % binaria contra 70.9 / 71.9 / 72.4 % INT8 en las tres redes,
  cada diferencia dentro de una desviación estándar. Las redes binarias encuentran más latidos S, las INT8 más N y V.
- **La receta fue elegida por validación cruzada por paciente** dentro de los pacientes de entrenamiento: tres canales de ritmo (RR)
  ayudan a ambos métodos, la aumentación de datos ayuda a INT8 y perjudica a binaria, por lo que ninguno la usa. También se informa un segundo punto de operación con
  menos falsas alarmas.
- **Más rápido y más pequeño en cuatro núcleos, exacto en todos:** 3.5-5.2× en el ESP32-S3 (motor vertical, que también
  supera al ESP-DL), 1.5-2.2× en el ESP32, 2.0-3.0× en el Cortex-M33 del Pico 2 contra CMSIS-NN; 1.3-10.1 KB de modelo
  contra 11.4-68.6 KB; cada chip ejecuta 100 % igual a la simulación entera.
- **No es un resultado clínico:** las clases raras se basan en muy pocos pacientes (75 % de los latidos S de test provienen de un
  solo registro), por lo que el valor predictivo positivo de S y F es bajo para ambos métodos.

## Las gráficas

Flash que usa cada modelo:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/flash_dark.svg">
  <img alt="Flash que usa cada modelo, SYMBEX contra INT8" src="../assets/flash.svg">
</picture>

ResNet-8, precisión contra latencia. Más arriba es más precisa, más a la izquierda es más rápida; la línea une las redes
que ninguna otra supera en las dos cosas:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/pareto_resnet8_dark.svg">
  <img alt="ResNet-8 en CIFAR-10, precisión contra latencia en el ESP32-S3 y el ESP32" src="../assets/pareto_resnet8.svg">
</picture>

## Las tablas de cada benchmark

Las tablas principales de cada benchmark, medidas en los chips con un solo núcleo. Las tablas completas, cada precisión y cada chip, están en el README de cada benchmark.

### Clasificación de imágenes: ResNet-8 ([`benchmarks/conv2d/cnn_cifar_resnet8`](../../benchmarks/conv2d/cnn_cifar_resnet8/))

CIFAR-10, contra la ResNet-8 INT8 oficial de MLPerf Tiny, pesos en flash, 3 semillas de entrenamiento, solo etiquetas. La red totalmente binaria (entrada en termómetro, todas las capas binarias) es la línea base; la red mixta (int8 en la primera capa, Bop, clasificador int8 con pooling, todas las demás capas binarias) es la receta actual y tiene su propia columna. TFLite Micro y ESP-DL: diciembre de 2026. SYMBEX totalmente binaria: S3 y Pico 2 en noviembre de 2026 (semilla 42 comprobada de nuevo el 15 de diciembre, dentro del 3 %), ESP32 el 15 de diciembre; mixta: diciembre de 2026.

| | **SYMBEX totalmente binaria** | *SYMBEX mixta* | MLPerf Tiny INT8 (TFLite Micro) | ESP-DL INT8 |
|---|---|---|---|---|
| Precisión | 71.28 ± 0.81 % | 76.68 ± 0.34 % | 86.97 % | 86.52 % |
| ESP32-S3, motor vertical | **10.36 ms (3.0× más rápido)**; preparado 6.44 ms (4.9×) | 9.69 ms (3.2×); preparado 6.01 ms (5.2×) | 31.28 ms | 14.94 ms |
| ESP32-S3, motor estándar | 39.19 ms (0.80×, TFLite más rápido) | 32.33 ms (empate) | 31.28 ms | |
| ESP32, motor vertical compacto | **44.94 ms (2.67× más rápido)**; estándar 63.25 ms | 48.61 ms (2.47×); estándar 62.55 ms | 120.14 ms | 692.71 ms |
| Raspberry Pi Pico 2, Cortex-M33 | **74.49 ms (6.1× más rápido)** | 67.77 ms (6.7×); vertical preparado 59.12 ms | 453.0 ms (CMSIS-NN, noviembre) | |
| Raspberry Pi Pico 2, Hazard3 RISC-V | **56.08 ms** | 57.93 ms | 5702 ms (kernels de referencia, los únicos que tiene TFLite Micro para él) | |
| Pesos | **24.3 KB** | 29.0 KB | 96.2 KB | 92.0 KB |
| RAM, ESP32-S3 | **14.8 KB** estándar; 62.6 KB vertical | 15.2 KB estándar; 54.2 KB vertical | 102.2 KB | 70.6 KB |
| Mismo resultado que su referencia de PC | **100 %** | **100 %** | 98.1 % | 100 % (400 imágenes) |

La red mixta gana 5.4 puntos por 4.7 KB más de flash, y es un poco más rápida en el S3 y el M33 (su primera capa int8 usa PIE / DSP) y un poco más lenta en Hazard3 y en el modo compacto del ESP32 clásico. Dimensionada para binario (16-32-128, bloques 1-1-2), la red totalmente binaria alcanzó 73.10 ± 0.23 % a la misma velocidad, y 74.45 ± 0.23 % con 16-64-128; se midieron en octubre-noviembre de 2026 contra el TFLite Micro anterior ([el benchmark](../../benchmarks/conv2d/cnn_cifar_resnet8/README.md#earlier-results-october-november-2026)).

### Detección de personas: FOMO, binario contra el mismo detector en INT8 ([`benchmarks/conv2d/fomo_voc_person`](../../benchmarks/conv2d/fomo_voc_person/))

Personas de Pascal VOC, imágenes de 96 × 96, una cuadrícula de 12 × 12 de centros de personas. La referencia INT8 es **la misma arquitectura**
entrenada con la misma receta. Diciembre 2026, pesos en flash, 3 semillas.

| | **SYMBEX, binario** | TFLite INT8 | ESP-DL INT8 |
|---|---|---|---|
| F1 | 30.17 ± 0.56 % | 30.22 ± 0.71 % | 30.11 ± 0.28 % |
| ESP32-S3, motor vertical | **49.45 ms (2.56× más rápido)**, 206 KB de RAM | 126.58 ms | 60.35 ms |
| ESP32-S3, motor estándar | 126.35 ms (empate), 79 KB de RAM | 126.58 ms | |
| ESP32 | **226.32 ms** | no cabe (su arena desborda la RAM) | no cabe |
| Flash | **41.2 KB** | 237.1 KB | 230 KB |
| Resultado igual a su referencia de PC | **100 %** | 100 % | 100 % (48 imágenes) |

La detección binariza bien: cada celda responde a una pregunta de sí/no, y el detector binario es tan preciso como el de INT8.

### Redes densas ([`benchmarks/mlp/mlp_fashion`](../../benchmarks/mlp/mlp_fashion/), [`benchmarks/mlp/mlp_digits`](../../benchmarks/mlp/mlp_digits/))

Fashion-MNIST, dimensionada para binaria (784-128-512-10: una primera capa estrecha, capas binarias anchas), contra INT8 de la misma
red; 3 semillas, solo etiquetas, pesos en flash a menos que se indique, diciembre de 2026 (motor estándar):

| | **SYMBEX, binaria** | INT8 (misma red) |
|---|---|---|
| Precisión | 87.51 ± 0.18 % | 89.97 ± 0.04 % (QAT); 88.60 % (TFLite, post-entrenamiento) |
| ESP32-S3 | **0.279 ms (41× más rápido)**; 0.153 ms con el motor vertical denso (experimento) | 11.45 ms (TFLite Micro) |
| ESP32-S3, pesos en RAM | **0.273 ms (1.37× más rápido)**; 0.153 ms vertical | 0.375 ms; ESP-DL 0.251 ms |
| ESP32 | **3.41 ms (9.1× más rápido)** | 31.10 ms |
| Raspberry Pi Pico 2, Cortex-M33 | **4.56 ms (6.9× más rápido)**; 1.52 ms con los pesos en RAM (1.9×) | 31.35 ms (CMSIS-NN); 2.90 ms en RAM |
| Raspberry Pi Pico 2, Hazard3 | **4.32 ms (8.7× más rápido)**; 1.32 ms con los pesos en RAM (7.3×) | 37.53 ms; 9.61 ms en RAM (kernels de referencia) |
| Flash | **27 KB** | 187 KB |
| RAM | **4.7 KB** | 6.7 KB |

INT8 QAT es 2.5 puntos más preciso; SYMBEX gana en velocidad y memoria. La pequeña red MLP Digits se ejecuta en 0.068 ms en el
ESP32-S3, 0.129 ms en el ESP32, y es la única que se ejecuta en un Arduino Uno.

### Reconocimiento de actividad: convoluciones 1D binarias ([`benchmarks/conv1d/har_ultracompact`](../../benchmarks/conv1d/har_ultracompact/))

UniMiB-SHAR (acelerómetro, 17 actividades), las cuatro redes del trabajo más cercano (Daghero et al. 2021,
ultracompactBNN), 3 semillas:

- **Con su propia librería binaria, en su propio entorno simulado RISC-V (GVSoC):** SYMBEX necesita **1.07-1.37×
  menos instrucciones** en las cuatro redes, también con sus propios pesos entrenados.
- **Con INT8 TFLite Micro, mismas arquitecturas, pesos en flash:** **1.8-2.4× más rápido** en el ESP32,
  **1.9-4.6× más rápido** en el ESP32-S3 (motor vertical, totalmente binario) y **3.3-7.9× más rápido** en el Cortex-M33 del Pico 2, con
  2-11× menos RAM (motor estándar) y 6.5-10× menos flash. INT8 es más preciso en estas pequeñas redes (alrededor de 9
  puntos en las grandes).
- **Donde deja de ser rentable ser completamente binario (una hipótesis de trabajo):** con una entrada de 8 bits como el
  acelerómetro, una primera capa con pesos int8 tarda lo mismo que la de 1 bit en los ESP32 (dentro de unos 2 %),
  es 1.05-2.34× más rápida que los planos de bits en el Pico 2, y es más precisa en las dos redes pequeñas (+4.5-4.8
  puntos, igual en las grandes).

### Arritmia en ECG: convoluciones 1D binarias en pacientes no vistos ([`benchmarks/conv1d/ecg_mitbih`](../../benchmarks/conv1d/ecg_mitbih/))

Base de datos MIT-BIH Arrhythmia, clases AAMI N / S / V / F, división inter-paciente (DS1 entrena, DS2 prueba), una ventana de 256 muestras por latido más tres canales RR, tres redes (s / m / l: 8-16-16, 16-32-32, 32-64-64 canales), mismas capas en ambos métodos, 3 semillas.

Precisión balanceada en los pacientes de test (media ± desviación estándar de la muestra):

| Red | SYMBEX binario | TFLite INT8 |
|---|---|---|
| s | 67.0 ± 5.7 % | 70.9 ± 7.5 % |
| m | 71.2 ± 4.0 % | 71.9 ± 5.6 % |
| l | **75.0 ± 6.7 %** | 72.4 ± 10.7 % |

Latencia por latido con los pesos en flash (ms, media sobre 3 semillas), SYMBEX (motor más rápido exacto) / INT8:

| Red | ESP32-S3 (vertical / ESP-NN) | ESP32 (ESP-NN) | Pico 2 Cortex-M33 (CMSIS-NN) | Pico 2 Hazard3 (kernels de referencia) |
|---|---|---|---|---|
| s | 0.850 / 3.092 (3.6×) | 3.136 / 4.632 (1.5×) | 5.71 / 11.66 (2.0×) | 5.75 / 225.48 (39×) |
| m | 1.620 / 6.780 (4.2×) | 7.899 / 12.224 (1.5×) | 11.74 / 35.10 (3.0×) | 10.55 / 799.95 (76×) |
| l | 4.071 / 21.449 (5.3×) | 23.813 / 53.029 (2.2×) | 30.36 / 383.44 (12.6×); ambos en RAM 29.60 / 89.52 (3.0×) | 23.25 / 3554.52 (153×) |

Tamaño del modelo 1,360 / 3,696 / 10,352 bytes contra 11.4 / 23.7 / 68.6 KB; RAM de SYMBEX 3.8-10.5 KB en total con el motor estándar, 14.7-28.8 KB con el vertical del S3 (arena de TFLite 8.7-45.9 KB en los ESP32). Hazard3 solo tiene los kernels de referencia de TFLite, por lo que esa columna mide lo que se ejecuta hoy, no lo mejor que puede hacer INT8. Cada ejecución en el chip da el 100 % de las clases de la simulación entera. El conjunto de test se puntuó tres veces, una por receta; el README del benchmark mantiene las tres y explica el segundo punto de operación (menos falsos positivos, macro F1 52-57 % binario contra 51-60 % INT8).

### Por qué es más rápido: contar bits contra multiplicar

`tools/dev/count_bench.py` mide la aritmética pura de cada chip en el mismo patrón de convolución: binario (conteo de bits)
contra int8 (multiplicación-acumulación).

| Chip | Binario contra int8, aritmética pura |
|---|---|
| ESP32 (sin SIMD) | **11-17× más rápido** |
| ESP32-S3 (8-bit SIMD, sin instrucción popcount) | 1.05-2.1× más rápido (el multiplicador SIMD cuenta los bits: `pie_swar`) |
| x86 (AVX2 / VNNI) | 1.5-3.8× |

Son bucles sueltos medidos en octubre de 2026, no redes completas: en el ESP32 el lado int8 es C simple, más lento que los
kernels actuales de ESP-NN. La aceleración de una red real está en [la primera tabla](#velocidad-flash-y-ram).

## Energía por inferencia

> [!NOTE]
> **Mediciones preliminares.** La energía se midió y los datos están abajo, pero están incompletos: el único medidor disponible fue un medidor USB leído a ojo en miliamperios-hora enteros, una ejecución por red, sin Pico 2. Una medición de energía adecuada necesita un medidor que el PC pueda leer. Estas mediciones de energía se realizaron entre el 14 y 15 de noviembre de 2026, con TFLite Micro en ESP-NN antes de la versión 1.6.0 y los motores SYMBEX de ese mes. TFLite Micro es mucho más rápido ahora (ResNet-8 en el ESP32 clásico: 717.8 → 120.1 ms; las redes 1D en el ESP32 son 3-8 veces más rápidas), por lo que la energía por inferencia INT8 es menor en aproximadamente la misma proporción y las proporciones de "menos energía" a continuación son más grandes de lo que serían hoy. Se mantienen como el registro de lo que se midió; una nueva medición con las librerías actuales es trabajo futuro.

Un medidor de energía USB entre el PC y la placa, leído a ojo en mAh enteros, mientras la placa repite una inferencia durante 10 minutos; una ejecución por red y método (semilla 42, pesos en flash), la placa inactiva se midió de la misma manera. Rangos: cada lectura puede variar 1 mAh en el sentido desfavorable. INT8 es TFLite Micro (el modelo de MLPerf Tiny para ResNet-8). Detalles por benchmark: [ResNet-8](../../benchmarks/conv2d/cnn_cifar_resnet8/ENERGY.md), [MLP](../../benchmarks/mlp/mlp_fashion/ENERGY.md), [HAR](../../benchmarks/conv1d/har_ultracompact/ENERGY.md), [ECG](../../benchmarks/conv1d/ecg_mitbih/ENERGY.md), [FOMO](../../benchmarks/conv2d/fomo_voc_person/ENERGY.md).

| Benchmark | ESP32: SYMBEX / INT8 mJ | Menos energía | Más rápido | ESP32-S3: SYMBEX / INT8 mJ | Menos energía | Más rápido |
|---|---|---|---|---|---|---|
| ResNet-8, *mixta* (stem int8 + Bop + clasificador con pooling) | 22.2 / 296 (vertical compacto) | **13.3×** (10.9-16.5) | 14.7× | 7.2 / 47.7 (vertical, 14 nov); 4.5 (preparado, 217 KB de RAM, 15 nov) | **6.6×** (6.1-7.1); **10.5×** (9.8-11.3) | 5.5×; 8.7× |
| MLP 784-128-512-10, totalmente binaria, motor estándar | 0.91 / 10.3 | **11.3×** (9.5-13.4) | 13.4× | 0.32 / 8.2 | **25.4×** (23.3-27.6) | 28.5× |
| HAR max, *mixta* (primera capa int8), motor estándar | 5.5 / 47.7 | **8.7×** (7.5-10.1) | 8.7× | 3.0 / 5.4 | **1.83×** (1.69-1.98) | 1.77× |
| ECG red m, totalmente binaria, motor estándar | 5.0 / 40.1 | **8.0×** (6.9-9.2) | 8.1× | 4.7 / 6.6 | **1.42×** (1.32-1.53) | 1.08× |
| FOMO persona, totalmente binaria, motor estándar | 96 / no cabe | — | — | 97 / 193 | **1.99×** (1.83-2.16) | 1.96× |

- Dos filas son redes mixtas, tal como se midieron en noviembre. La ResNet-8 totalmente binaria no se midió en energía; la red HAR max con primera capa int8 corre a la velocidad de la totalmente binaria en ambos ESP32 (dentro de un 2 %), así que su fila queda cerca de la red totalmente binaria.
- "Más rápido" se mide durante la ejecución de energía en sí misma (semilla 42), por lo que puede diferir un poco de las tablas de latencia de 3 semillas: ECG m en el S3 es 1.08× aquí contra 1.13× sobre 3 semillas.
- La ganancia de energía sigue la ganancia de velocidad: la placa consume aproximadamente la misma potencia con cualquiera de los modelos (ESP32: 0.33-0.46 W en cada ejecución; S3: 0.69-0.99 W). Las diferencias de potencia en el S3 van en ambas direcciones: TFLite consumió más en ResNet-8 (0.92 contra 0.77 W) y ECG (0.99 contra 0.75 W), lo mismo en HAR y FOMO, menos en MLP (0.69 contra 0.78 W). La causa no se midió.
- En el S3, el motor vertical preparado (listas y umbrales precalculados, 217 KB de RAM) consume 1.51× menos energía por imagen que el motor vertical por defecto (1.39-1.64×) con 1.60× la velocidad: leer las tablas preparadas cuesta mucho menos que el trabajo que ahorran.
- MLP en el S3 con los pesos en RAM en ambos lados: 0.38 contra 0.68 mJ, 1.79× (1.66-1.92×). Mover el modelo de TFLite de flash a RAM lo llevó de 8.18 a 0.68 mJ por inferencia; por qué (esperas de la flash u otros costes) no se midió.
- El S3 lee aproximadamente 20 % más a través del puerto USB-C del medidor que a través de su puerto USB-A (el ESP32 no); cada número del S3 usa el puerto USB-A.
- Toda la placa en el puerto USB (chip, regulador, puente USB), como lo alimentaría una batería.
- En el ESP32, pesos en RAM contra flash (motor estándar) leen lo mismo 13 mAh: el medidor no puede ver la diferencia; RAM cuesta 5 % menos por imagen solo porque es 5 % más rápido.

## Lo que aprendimos

1. **Sin SIMD, contar bits gana por sí solo.** En el ESP32 clásico las redes completas corren 1.5-9.1× más rápido que con
   TFLite Micro. En el ESP32-S3, cuya unidad SIMD acelera INT8, el motor estándar empata o pierde en las redes 2D, y hace
   falta el motor vertical para ser 1.9-5.2× más rápido en las convolucionales.
2. **Lo binario no reemplaza a INT8 en clasificación fina.** En CIFAR-10 incluso la mejor receta binaria queda 10 puntos
   atrás. Un [estudio](../../benchmarks/experiments/training_gap/) encontró que la causa es sobre todo la capacidad, no
   el entrenamiento: la ResNet-8 binaria ajusta el 72 % de sus imágenes de entrenamiento, su gemela de precisión
   completa el 92 %.
3. **La detección y las tareas de sí o no se binarizan bien.** El detector de personas binario es tan preciso como el
   INT8, 2.56× más rápido en el ESP32-S3, 5.7× más pequeño y el único que cabe en el ESP32 clásico. En latidos de ECG los
   dos empatan dentro de una desviación estándar, con errores distintos.
4. **Dimensiona la red para binario.** Su mejor forma no es la de INT8: una primera capa angosta y capas binarias anchas
   (MLP 784-128-512-10), etapas iniciales más delgadas y una última más ancha (ResNet-8 16-32-128: +1.8 puntos a la misma
   velocidad, medido en octubre-noviembre de 2026).
5. **Una entrada de 8 bits merece una primera capa de 8 bits** cuando importa la precisión: es más precisa con píxeles
   (ResNet-8) y en las redes pequeñas del acelerómetro, en un tiempo parecido si el chip tiene SIMD.
6. **Por byte, los enteros de pocos bits son más precisos.** INT2 e INT4 superan a un bit con el mismo tamaño de modelo;
   un bit gana en velocidad y en los chips más pequeños.
7. **Exacto, o no cuenta.** Cada modelo se verifica bit a bit: el C en la PC y en el chip tiene que ser igual a la
   simulación entera, entrada por entrada.
8. **El otro lado también mejora.** En noviembre de 2026 la ResNet-8 mixta era 14.8× más rápida que TFLite Micro en el ESP32
   clásico (48.6 contra 717.8 ms). ESP-NN 1.6.0 llevó el INT8 a 120.1 ms, y la misma red de SYMBEX es hoy 2.47× más
   rápida. Una aceleración solo significa algo con su fecha y las versiones de sus librerías.

## Trabajo futuro

- Energía nuevamente con las librerías actuales (TFLite Micro con ESP-NN 1.6.0, los motores SYMBEX actuales), también en el Pico 2; un medidor que el PC pueda leer, para números más precisos.
- El gráfico de precisión contra latencia del MLP redibujado con los números de bajos bits de diciembre de 2026.
- El motor vertical denso (los 0.153 ms del MLP en el S3) movido a `lib_symbex`, por lo que el MLP también supera a ESP-DL con los pesos en RAM.
- FP32 en el chip para FOMO (todavía no medido), y TFLite Micro en el Pico 2 para FOMO y Digits.
- Un kernel de primera capa int8 para Hazard3: ahí la primera capa int8 todavía es un poco más lenta que el termómetro.
