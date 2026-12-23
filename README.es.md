<p align="center">
  <img src="docs/assets/symbex-1-banner.jpg" alt="SYMBEX-1, redes neuronales binarias para microcontroladores" width="100%">
</p>

<p align="center"><b>Redes neuronales binarias, de extremo a extremo, medidas en chips reales.</b></p>

<p align="center">
  <a href="https://github.com/Eden-sudo/Symbex-1/releases"><img src="https://img.shields.io/github/v/release/Eden-sudo/Symbex-1?color=14b8a6&label=release" alt="release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Eden-sudo/Symbex-1?color=0d9488&label=license" alt="license"></a>
  <a href="https://symbex-1.pages.dev/"><img src="https://img.shields.io/badge/sitio-symbex--1.pages.dev-0f766e" alt="sitio"></a>
  <a href="benchmarks/"><img src="https://img.shields.io/badge/chips-ESP32%20%7C%20ESP32--S3%20%7C%20RP2350%20%7C%20AVR-115e59" alt="chips"></a>
  <a href="https://github.com/Eden-sudo/Symbex-1/pulls"><img src="https://img.shields.io/badge/PRs-welcome-f97316" alt="PRs"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/read-in%20English-334155" alt="read"></a>
</p>

**SYMBEX-1 convierte una red neuronal en una binaria (un bit por peso y por activación) y la ejecuta en C puro en un
microcontrolador.** Le das un modelo de PyTorch (uno denso, o una red hecha con las capas binarias de SYMBEX), tus datos y los
límites de tu chip; entrena la red binaria, la
convierte a C solo con enteros y comprueba en tu placa que el C da exactamente las respuestas de su simulación. Está
hecho para chips con unos cientos de KB de RAM y sin punto flotante, donde un modelo INT8 es demasiado grande o lento.

## Cómo se usa

1. **Describe el trabajo** en un `symbex.toml`: la red, los datos y los límites del chip
   ([`tools/configs/example.toml`](tools/configs/example.toml) tiene todas las opciones, comentadas).
2. **Ejecuta el CDT**, el compilador de SYMBEX ([docs/es/cdt.md](docs/es/cdt.md)), desde `tools/`: `python cdt.py symbex.toml`.
   Entrena la red binaria, pliega la escala y la BatchNorm en un umbral entero por salida, escribe un header de C y
   comprueba el C contra la simulación entera del modelo en la PC y, con una placa conectada, en el chip.
3. **Agrégalo a tu firmware**: copia [`lib_symbex`](Symbex1_PIO/lib/lib_symbex/) y el header generado a tu proyecto
   (PlatformIO o cualquier compilador de C) y llama a la función de inferencia. Todo modelo exportado, denso o
   convolucional, tiene la misma llamada única, `symbex_mlp_infer` (el nombre es histórico: los primeros modelos eran
   MLP); [`Symbex1_PIO/src/main.cpp`](Symbex1_PIO/src/main.cpp) es un ejemplo completo:

   ```c
   #include "model_symbex.h"   // escrito por el CDT: pesos, umbrales, buffers; incluye lib_symbex

   int cls = symbex_mlp_infer(input);   // input: SYMBEX_MLP_N_INPUTS valores uint8_t (píxeles o muestras)
   ```

**Soportado:** capas densas, convoluciones 1D y 2D, atajos residuales, max pooling; como opción, una primera capa int8
y un clasificador int8 con pooling. El CDT binariza por sí solo un modelo denso de PyTorch; las redes convolucionales se
escriben con las capas binarias de SYMBEX (ver los [benchmarks](benchmarks/)). **Todavía no:** convoluciones depthwise,
capas recurrentes. **Chips:** ESP32, ESP32-S3 (con un segundo motor para su unidad SIMD), Raspberry Pi Pico 2 / RP2350
(núcleos Cortex-M33 y Hazard3 RISC-V), AVR (Arduino Uno) y cualquier compilador de C en una PC.

## Cómo empezar

Para probarlo en cinco minutos (cada bloque empieza en la raíz del repositorio):

```
# la librería en tu placa (PlatformIO): el ejemplo tiene que imprimir "8/8 equal to the PC simulation"
(cd Symbex1_PIO && pio run -t upload && pio device monitor -b 115200)

# las pruebas de la librería (gcc)
python Symbex1_PIO/lib/lib_symbex/tests/run_tests.py

# un modelo con el CDT, y después en una placa (los dos desde tools/)
cd tools
python cdt.py symbex.toml
python chip_test.py <carpeta de salida> --board esp32 --port /dev/ttyUSB0
```

Requisitos: Python con PyTorch; gcc; PlatformIO y pyserial para el chip; TensorFlow para las referencias INT8.

## Qué tiene de distinto

Las redes binarias no son nuevas: han corrido en FPGA (FINN), en teléfonos (daBNN, Larq) y en microcontroladores (eBNN,
McDanel et al. 2017; ultracompactBNN, Daghero et al. 2021; CBin-NN, Sakr et al. 2024). Lo que SYMBEX-1 añade:

- **Comprobado, no supuesto.** Cada modelo exportado se compara bit a bit con su simulación entera, en la PC y en el
  chip, y tiene que coincidir en el 100 % de las entradas verificadas.
- **Medido contra lo que la gente despliega.** Cada número de abajo es la misma red medida contra TensorFlow Lite Micro
  INT8 en el mismo chip: cuatro núcleos de tres arquitecturas (Xtensa, Arm Cortex-M33, RISC-V), tres semillas, el
  conjunto de prueba usado una sola vez. El AVR del Arduino Uno, donde TFLite Micro no corre, se muestra aparte.

## ¿Por qué binario?

Un microcontrolador tiene unos cientos de KB de RAM, unos pocos MB de flash y muchas veces ni SIMD ni unidad de punto
flotante. Una red INT8 multiplica y suma un byte por cada peso. Una red binaria guarda **un bit** por peso y convierte
cada multiplicación en una operación de bits y un conteo:

- **8× menos memoria para los pesos que INT8** (32× menos que FP32): ResNet-8 necesita 24 KB de flash en vez de 96 KB.
- **Contar en vez de multiplicar.** De 32 a 128 pesos a la vez: XOR o AND, y después un conteo de bits. En un chip sin
  SIMD, como el ESP32 clásico, esa aritmética es 11-17× más barata que la multiplicación-suma int8 (medido con
  `tools/dev/count_bench.py`).
- **Nada de punto flotante.** La escala, la BatchNorm y la activación se pliegan en un umbral entero por salida:
  `bit = (conteo >= T)`.

> [!IMPORTANT]
> **Las redes binarias no reemplazan a INT8: las dos optimizan cosas distintas.** INT8 es la comparación que importa
> porque es lo que casi todo el mundo despliega, y conserva la precisión del modelo en punto flotante. Un bit por peso
> cede parte de ella, desde nada hasta más de diez puntos según la tarea (ver la tabla de abajo), a cambio de **pesos
> 8× más pequeños y operaciones de bits en vez de multiplicaciones**. SYMBEX sirve cuando la latencia, la memoria o un
> chip muy pequeño importan más que los últimos puntos de precisión. Las gráficas de abajo muestran exactamente cuánto
> cede cada lado.

Entre las dos están las redes INT4, INT2 y ternarias. [`tools/lowbit`](tools/lowbit/) las entrena y las mide en los
mismos chips con los kernels multiplicación-suma de ESP-NN y nuestro propio empaquetado. Esos números salen de nuestro
código, no de una herramienta oficial, así que son líneas base exploratorias, no una comparación objetiva; sirven para
ver dónde queda cada ancho de bit.

| Lo binario conviene | INT8 es la mejor opción |
|---|---|
| El chip no tiene SIMD (ESP32 clásico, RISC-V pequeños, AVR) | El chip tiene una unidad SIMD int8 potente y RAM de sobra |
| El modelo INT8 no cabe en el chip | Cada punto de precisión importa |
| Preguntas de sí o no: detección, presencia, activación | Muchas clases que solo difieren en detalles finos (como CIFAR-10) |
| Un presupuesto de latencia estricto, o muchas inferencias por segundo | |

## Lo que medimos

### ResNet-8: velocidad a cambio de precisión

Cada punto es una red: más arriba es más precisa, más a la izquierda es más rápida. La latencia se mide en el chip; la
precisión es la del modelo en las 10,000 imágenes de prueba, en la PC (en el chip, SYMBEX da la clase de su simulación
en el 100 % de las imágenes, TFLite Micro la del intérprete de la PC en el 98.1 %). La línea une los puntos que ningún
otro supera en los dos ejes a la vez; "vertical" es el motor de SYMBEX para la unidad SIMD del ESP32-S3.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pareto_resnet8_dark.svg">
  <img alt="ResNet-8 en CIFAR-10, precisión contra latencia en el ESP32-S3 y el ESP32: SYMBEX contra INT8" src="docs/assets/pareto_resnet8.svg">
</picture>

- **INT8 es la más precisa:** el modelo oficial de MLPerf Tiny llega a 87.0 % en CIFAR-10. La ResNet-8 completamente
  binaria llega a 71.3 %, y a 76.7 % con la primera capa y el clasificador en 8 bits: de 10 a 16 puntos menos.
- **La binaria es mucho más rápida:** en el ESP32-S3, 9.70 ms contra 52.0 ms (5.4×) con el [motor vertical](docs/es/vertical.md), y 6.02 ms (8.6×) en su
  modo preparado (217 KB de RAM);
  en el ESP32 clásico, 48.6 ms contra 717.8 ms (14.8×) con el modo compacto del motor vertical (200 KB de RAM; el motor
  estándar 62.5 ms, 79 KB); en la Raspberry Pi Pico 2 (Cortex-M33), 67.8 ms contra 453 ms
  con CMSIS-NN (6.7×).
- **Y mucho más pequeña:** 24-29 KB de flash contra 96 KB.

TFLite Micro es la ruta INT8 que usa casi todo el mundo, no el INT8 más rápido posible: ESP-DL de Espressif ejecuta
ResNet-8 en 14.8 ms en el ESP32-S3 (una prueba rápida, no está en la gráfica). El motor vertical sigue siendo más
rápido ahí: 1.53× con los pesos en flash, y contra ESP-DL con sus pesos en RAM (9.8 ms, 147 KB) 1.39× en el modo compacto
(7.07 ms, 138 KB de RAM de trabajo, pesos en flash) y 1.63× en el modo preparado (6.02 ms, 217 KB); [Resultados](docs/es/results.md#qué-tan-rápido-podría-ser-int8) tiene la comparación y
lo que falta medir.

### El MLP: un bit contra INT8, INT4 e INT2

Una sola red para todos los métodos (784-128-512-10, la misma receta, split de validación, 3 semillas),
Fashion-MNIST en el ESP32-S3, librerías de diciembre de 2026: los enteros de pocos bits son 1.4-2.3 puntos más precisos
(INT8 QAT 90.17 %, binaria 87.91 %); con los pesos en flash lo binario es 40× más rápido que INT8 (0.279 contra
11.29-11.45 ms), con los pesos en RAM ESP-NN llamado directamente es 1.07× más rápido que el motor estándar de SYMBEX
(0.255 contra 0.273 ms; TFLite Micro 0.375 ms). Detalles: [mlp_fashion](benchmarks/mlp/mlp_fashion/README.md), sección 0.

### Todos los benchmarks, lado a lado

La misma red en el mismo chip, binaria contra INT8 de TFLite Micro:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speedup_dark.svg">
  <img alt="Aceleración de SYMBEX sobre INT8 de TensorFlow Lite Micro por benchmark y chip" src="docs/assets/speedup.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/flash_dark.svg">
  <img alt="Flash que usa cada modelo, SYMBEX contra INT8" src="docs/assets/flash.svg">
</picture>

| Benchmark | Precisión, SYMBEX / INT8 | Velocidad | Memoria |
|---|---|---|---|
| [ResNet-8](benchmarks/conv2d/cnn_cifar_resnet8/), imágenes CIFAR-10 | 76.7 / 87.0 % | de 5.0-8.6× (ESP32-S3, según la RAM usada) a 14.8× (ESP32) más rápida | 29 / 96 KB de flash |
| [FOMO](benchmarks/conv2d/fomo_voc_person/), detección de personas | **F1 31.2 / 30.1 % (INT8 entrenado con menos presupuesto)** | 2.0× más rápido (ESP32-S3); solo SYMBEX cabe en el ESP32 | 41 / 236 KB de flash |
| [MLP](benchmarks/mlp/mlp_fashion/), Fashion-MNIST | 87.5 / 89.8 % | 28× (flash) y 2.1× (RAM) en el ESP32-S3, 8.8× en el ESP32 (a medir de nuevo: 13.4× con la librería actual, corrida de energía) | 27 / 187 KB de flash |
| [Convoluciones 1D](benchmarks/conv1d/har_ultracompact/), reconocimiento de actividad | INT8 9-23 puntos mejor (peor en la red más pequeña) | 5.3-10.4× (ESP32), 1.47-1.90× (ESP32-S3) | 7-10× menos flash |
| [ECG](benchmarks/conv1d/ecg_mitbih/), latidos arrítmicos (entre pacientes) | balanceada 67-75 / 71-72 %, empate dentro de la dispersión | 6.0-13.4× (ESP32), 2.0-12.6× (Pico 2 M33, flash; 3.0× para l con ambos en RAM), 1.04-1.59× (ESP32-S3) | 6.6-8.6× menos flash |
| [Dígitos](benchmarks/mlp/mlp_digits/), en un Arduino Uno | 94.5 % (FP32 con la misma entrada 94.4 %) | 5.3 ms en un AVR de 16 MHz | 3.4 KB de flash, 0.21 KB de RAM |

Contra otra librería binaria, ultracompactBNN (Daghero et al. 2021), en su propio procesador RISC-V simulado, SYMBEX
necesita 1.07-1.37× menos instrucciones en sus cuatro redes. Todas las tablas, chips y semillas:
[docs/es/results.md](docs/es/results.md).

## Lo que aprendimos

1. **Lo binario rinde más donde el chip no tiene SIMD.** En el ESP32 clásico, contar bits es un orden de magnitud más
   barato que multiplicar bytes (5.3-14.8× en redes completas). En el ESP32-S3, cuya unidad SIMD acelera INT8, el
   motor estándar gana por 1.0-2.0× en redes convolucionales, y superar a la propia librería INT8 de Espressif necesitó
   un motor dedicado (vertical: 5.0-8.6× más rápido que TFLite Micro en ResNet-8, según su RAM).
2. **Lo binario no reemplaza a INT8 en clasificación fina.** En CIFAR-10 incluso la mejor receta binaria queda 10
   puntos atrás. Un [estudio](benchmarks/experiments/training_gap/) encontró que la causa es sobre todo la capacidad, no
   el entrenamiento: la ResNet-8 binaria ajusta el 72 % de sus imágenes de entrenamiento, su gemela de precisión completa
   el 92 %.
3. **La detección y las tareas de sí o no se binarizan bien.** El detector de personas binario es tan preciso como el
   INT8 (entrenado con menos presupuesto), 2× más rápido en el ESP32-S3, 6× más pequeño y el único que cabe en el ESP32 clásico. En latidos de ECG
   (cuatro clases AAMI, pacientes de prueba nunca vistos en el entrenamiento) binaria e INT8 empatan dentro de una
   desviación estándar, con errores distintos.
4. **Dimensiona la red para binario.** Su mejor forma no es la de INT8: una primera capa angosta y capas binarias
   anchas (MLP 784-128-512-10), etapas iniciales más delgadas y una última más ancha (ResNet-8 16-32-128: +1.8 puntos a
   la misma velocidad).
5. **Una entrada de 8 bits merece una primera capa de 8 bits.** Para los píxeles (ResNet-8) y el acelerómetro (1D), una
   primera capa int8 es más precisa, y más rápida donde el chip tiene SIMD.
6. **Por byte, los enteros de pocos bits son más precisos.** INT2 e INT4 superan a un bit con el mismo tamaño de
   modelo; un bit gana en velocidad y en los chips más pequeños.
7. **Exacto, o no cuenta.** Cada modelo se verifica bit a bit: el C en la PC y en el chip tiene que ser igual a la
   simulación entera, entrada por entrada.

## Cómo funciona

El motor, paso a paso:

1. **Todas las capas son binarias.** Pesos y activaciones son de un bit. Una convolución es un conteo de bits (AND o
   XOR seguido de popcount); un atajo residual es un OR de bits; el pooling es un OR.
2. **La entrada también se convierte en bits.** Cada píxel entra como un termómetro (8 niveles por color), así que la
   primera capa es binaria como las demás. Las redes densas leen la entrada uint8 directamente (8 bits × pesos de 1
   bit). Como opción, la primera capa y el clasificador quedan en int8 (más precisos,
   ver arriba).
3. **Todo lo demás se pliega en enteros.** La escala, la BatchNorm y la activación se reducen a un umbral entero por
   salida: `bit = (conteo >= T)`. Nada de punto flotante en la inferencia.
4. **El método de conteo se elige por chip.** Una instrucción nativa de popcount donde la hay, una tabla de 64 KB o
   SWAR en el ESP32, el multiplicador SIMD en el ESP32-S3. `count_bench.py` los mide; la librería elige el más rápido.
5. **Exacto bit a bit, siempre.** El C compilado, en la PC y en el chip, tiene que reproducir la simulación entera del
   modelo al 100 % en cada entrada verificada (el conjunto de validación): cada modelo exportado se verifica, siempre.

[docs/es/how-it-works.md](docs/es/how-it-works.md) lo explica con diagramas.

## Metodología

El estándar completo, las referencias y cómo repetir un benchmark: [docs/es/methodology.md](docs/es/methodology.md). En resumen:

- **Misma arquitectura** siempre que SYMBEX se compara con INT8 (el modelo oficial de MLPerf, o la misma red entrenada
  con la misma receta); una red binaria redimensionada se compara con INT8 redimensionado igual.
- **Referencia independiente:** INT8 con el convertidor oficial de TensorFlow Lite y TensorFlow Lite Micro, en un
  entorno aparte que no importa nada de SYMBEX.
- **Medido en el chip:** medianas de 1000 inferencias, un núcleo, a la frecuencia de fábrica (240 MHz en los chips
  ESP32, 150 MHz en la Pico 2); la RAM medida en el chip.
- **Solo la SRAM interna:** la memoria de trabajo de todos los métodos queda en la SRAM propia del chip (unos cientos
  de KB), nunca en la PSRAM externa: todos los chips la tienen, es rápida, y TFLite Micro / ESP-DL se miden igual.
  "No cabe" quiere decir "no cabe en la SRAM interna" ([por qué](docs/es/methodology.md#primero-la-sram-interna)). Un
  motor más rápido se muestra siempre con la RAM que cuesta.
- **Tres semillas para ambos métodos** (42, 43, 44; salvo el modelo publicado de MLPerf Tiny, uno solo): la precisión
  como media ± desviación estándar.
- **Split de validación:** cada decisión (checkpoint, umbral, variante, forma) se toma en un split de validación sacado
  de los datos de entrenamiento; el conjunto de prueba se evalúa una sola vez. Una revisión encontró lugares donde el
  conjunto de prueba se había usado para elegir; se corrigieron y las cifras afectadas se volvieron a medir (octubre de
  2026).

## Estado actual y próximos pasos

Hecho: convoluciones 2D y 1D completamente binarias, redes densas, cuatro chips y cinco núcleos (ESP32, ESP32-S3, los dos
núcleos de la Raspberry Pi Pico 2, el AVR del Arduino Uno), el motor vertical para el ESP32-S3, y la primera capa y el clasificador int8 como opciones
(noviembre de 2026).

- **Energía (14-15 nov. 2026):** medida con un medidor USB, una corrida de 10 minutos por caso ([ResNet-8](benchmarks/conv2d/cnn_cifar_resnet8/ENERGY.md)):
  una imagen cuesta 6.6× menos energía que con TFLite Micro INT8 en el ESP32-S3 (7.2 frente a 47.7 mJ) y 13× menos en
  el ESP32 clásico (22 frente a 296 mJ). En el ESP32 clásico también los demás benchmarks: MLP 11×, HAR 8.7×, ECG 8.0×
  menos energía por inferencia; FOMO 96 mJ por imagen, donde TFLite Micro no cabe.
  En el S3 todos los benchmarks gastan menos energía también: MLP 25×, FOMO 2.0×, HAR 1.8×, ECG 1.4×, ResNet-8 con el
  motor preparado 10.5× (4.5 mJ) ([docs/es/results.md](docs/es/results.md#energía-por-inferencia)).

Lo siguiente:

- **Una sola versión de la librería:** medir de nuevo cada resultado con la lib_symbex actual (algunas tablas vienen
  de versiones anteriores, por ejemplo la MLP en el ESP32 clásico).
- **Energía en la Pico 2.**
- **ESP-DL** como referencia INT8 completa (3 semillas, todo el conjunto de prueba, todos los benchmarks).
- **FOMO reentrenado** con el nuevo split de validación fijo.

## Estructura del repositorio

```
Symbex1_PIO/               proyecto de PlatformIO
  lib/lib_symbex/          el motor en C (include/, src/, hal/) y tests/run_tests.py (pruebas de exactitud, todas las HAL)
  src/main.cpp             ejemplo mínimo: una red de demostración verificada contra su simulación en la PC, en tu placa
tools/
  cdt.py                   el CDT: configuración (TOML) -> entrenar -> exportar -> validar -> chip
  chip_test.py             corre un modelo exportado en una placa: exactitud, precisión, latencia por capa, RAM
  compiler_core/           la librería detrás del CDT
  configs/                 example.toml: todas las opciones, comentadas
  lowbit/                  referencias INT8 / INT4 / INT2 (Brevitas, kernels de ESP-NN) para cualquier benchmark
  dev/                     herramientas de desarrollo: fine_profile.py (tiempo por función de la librería),
                           count_bench.py (aritmética pura de cada chip), train_bench.py
benchmarks/                comparaciones reproducibles contra TensorFlow Lite Micro: mlp/, conv1d/, conv2d/, experiments/
tests/                     pruebas de Python (pytest -q desde la raíz)
docs/                      documentación: en/ (inglés: how-it-works, cdt, library, results, ...), es/ (español),
                           assets/ (gráficas)
```

## Versiones anteriores

La versión 2 reportaba resultados en el conjunto Digits de scikit-learn con los métodos `gated` y `bitslice`. Durante la
revisión de la versión 3 se encontraron errores en esos métodos; esos resultados no se reportan hasta que los métodos se
reconstruyan y se vuelvan a medir. El primer motor convolucional de la versión 3 (con una primera capa int8 aprendida)
fue reemplazado por el motor completamente binario de arriba.

## Cómo citarlo

Si usas SYMBEX-1, por favor cita este repositorio.

## Colaboradores

- **Carlos Duarte (Edén)**, Panamá, [Eden-sudo](https://github.com/Eden-sudo): creador y líder. Diseño del método, el
  motor en C y su motor vertical, el compilador (CDT), los benchmarks y las mediciones en los chips.
- **Obed Gonzales**, [Obed0101](https://github.com/Obed0101): el conjunto de tests de Python; el método ternario, desde el
  compilador hasta su kernel en C; las primeras referencias INT4 / INT2 y el Pareto de precisión contra bytes; el
  arreglo de una fuga entre validación y test en el compilador; piezas para FOMO multiclase; para el modelo de
  lenguaje pequeño, sus tests, capas binarias factorizadas y herramientas de PC (muestreo, chat, datos de sensores,
  importar modelos, presupuesto de memoria, energía por token); los tests en macOS; la revisión automática de código con MendCode.
- **Abrahan Aparicio**, [abrahandejesusaparicio-code](https://github.com/abrahandejesusaparicio-code): detección de
  personas (FOMO) en el ESP32 clásico: mediciones con 3 semillas, tests de la métrica de detección, la partición de
  validación fija que eliminó una fuga de datos, y el reentrenamiento binario e INT8 con ella; el arreglo del
  exportador que permite verificar FOMO en la placa; revisión de los kernels de convolución 1D (encontró un
  desbordamiento de enteros); el modelo de lenguaje de 260K reproducido en un segundo ESP32.

## Uso de IA

Claude (Anthropic) ayudó con la programación, las pruebas, el análisis de datos y la documentación. Gemini (Google)
ayudó a buscar trabajos relacionados. MendCode hizo revisiones automáticas del código. Los autores
dirigen el diseño y los experimentos y son responsables de los resultados.

## Licencia

SYMBEX-1 es software libre bajo la [GNU AGPL-3.0](LICENSE). En resumen (lo que vale es el texto de la licencia):

- Puedes usarlo, estudiarlo, modificarlo y compartirlo, también con fines comerciales.
- Si lo distribuyes, o distribuyes un producto o firmware que lo incluye, debes dar a quien lo recibe el código fuente
  correspondiente bajo la misma licencia, y conservar los avisos de autoría. Lo mismo si lo modificas y lo ofreces a
  usuarios a través de una red.
- Para usarlo en un producto de código cerrado necesitas un permiso aparte de los autores: abre un issue para pedirlo.

Versión en inglés: [README.md](README.md)
