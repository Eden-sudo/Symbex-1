<p align="center">
  <img src="docs/assets/symbex-1-banner.jpg" alt="SYMBEX-1, redes neuronales binarias para microcontroladores" width="100%">
</p>

<p align="center"><b>Redes neuronales binarias, de extremo a extremo, medidas en chips reales.</b></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Eden-sudo/Symbex-1?color=0d9488&label=license" alt="license"></a>
  <a href="https://symbex-1.pages.dev/"><img src="https://img.shields.io/badge/sitio-symbex--1.pages.dev-0f766e" alt="sitio"></a>
  <a href="benchmarks/"><img src="https://img.shields.io/badge/chips-ESP32%20%7C%20ESP32--S3%20%7C%20RP2350%20%7C%20AVR-115e59" alt="chips"></a>
  <a href="https://github.com/Eden-sudo/Symbex-1/pulls"><img src="https://img.shields.io/badge/PRs-welcome-f97316" alt="PRs"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/read-in%20English-334155" alt="read"></a>
</p>

**SYMBEX-1 reduce una red neuronal a un bit por peso y la ejecuta en un microcontrolador pequeño.** Tú pones un modelo de
PyTorch y tus datos. SYMBEX entrena la red binaria, la escribe en C puro solo con enteros y comprueba en tu placa que el
chip da exactamente las mismas respuestas que la PC.

## La idea

Una red INT8 normal guarda cada peso en 8 bits y multiplica. Una red binaria guarda cada peso en **1 bit**, así que
multiplicar se vuelve comparar bits y contarlos:

```
entrada   1 0 1 1 0 1 0 0
pesos     1 1 1 0 0 1 0 1
¿iguales? 1 0 1 0 1 1 1 0   ->  5 aciertos  ->  ¿5 >= umbral?  ->  bit de salida: 1 o 0
```

El chip compara 32 de estos a la vez, o 128 con la unidad SIMD del ESP32-S3. El modelo queda más pequeño y más
rápido, y el precio es la precisión: a veces nada, a veces mucho. [Cómo funciona, con diagramas](docs/es/how-it-works.md).

## Lo que medimos

La misma red en el mismo chip, binaria contra INT8 con TensorFlow Lite Micro. De la tarea que no pierde nada a la que
más pierde:

| Tarea | Precisión, binaria / INT8 | Velocidad en el ESP32-S3 | Velocidad en el ESP32 | Tamaño del modelo, binaria / INT8 | RAM en el ESP32-S3, binaria / INT8 |
|---|---|---|---|---|---|
| [Encontrar personas](benchmarks/conv2d/fomo_voc_person/) (FOMO) | F1 30.2 / 30.2 %: **empate** | **2.6× más rápida** | **solo cabe la binaria** | 41 / 237 KB | 206 / 229 KB |
| [Latidos](benchmarks/conv1d/ecg_mitbih/) (ECG) | 75.0 / 72.4 %: **empate** ¹ | **5.2× más rápida** | **2.2× más rápida** | 10 / 69 KB | 29 / 46 KB |
| [Ropa](benchmarks/mlp/mlp_fashion/) (Fashion-MNIST) | 87.5 / 90.0 % | **41× más rápida** ² | **9.1× más rápida** | 27 / 187 KB | 4.7 / 6.7 KB |
| [Actividad humana](benchmarks/conv1d/har_ultracompact/) (HAR) | 58.8 / 67.9 % | **4.2× más rápida** | **2.2× más rápida** | 6 / 43 KB | 23 / 25 KB |
| [Fotos pequeñas](benchmarks/conv2d/cnn_cifar_resnet8/) (CIFAR-10, ResNet-8) | 71.3 / 87.0 % ³ | **3.0× más rápida** | **2.7× más rápida** | 24 / 96 KB | 63 / 102 KB |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speedup_dark.svg">
  <img alt="Cuántas veces más rápido es SYMBEX que INT8 de TensorFlow Lite Micro, por benchmark y chip" src="docs/assets/speedup.svg">
</picture>

Redes completamente binarias, 3 semillas, pesos en flash, librerías actuales (diciembre de 2026). HAR y ECG muestran la
red más grande de cada benchmark. [Todas las tablas, con las fechas, la Pico 2 y ESP-DL](docs/es/results.md).

- **La velocidad se paga con RAM.** ResNet-8 en el ESP32-S3 también corre en 15 KB, pero entonces es más lenta que INT8
  (0.80×, "standard" en la gráfica). En el ESP32 clásico su 2.7× usa 215 KB, contra 75 KB de INT8; con 79 KB es 1.9× más
  rápida.
- **Por qué el ESP32-S3 gana más.** Nuestro motor más rápido para convoluciones usa su unidad SIMD para contar 128
  posiciones a la vez. El ESP32 clásico no tiene unidad SIMD.
- **¿Viste aquí 14.8× antes?** Era correcto en noviembre de 2026, para ResNet-8 con los extremos en 8 bits en el ESP32
  clásico. Los kernels actuales de TensorFlow Lite Micro corren esa red INT8 6× más rápido (de 718 a 120 ms), así que hoy es
  2.5×.
- ¹ Precisión balanceada en pacientes nunca vistos en el entrenamiento; la diferencia está dentro de la dispersión entre
  semillas.
- ² Con los pesos en RAM en vez de flash, la ventaja baja a 1.37×.
- ³ Con la primera capa y el clasificador en 8 bits sube a 76.7 %. El INT8 es el modelo oficial de MLPerf Tiny.

También corre donde TensorFlow Lite Micro no: en un **Arduino Uno** lee [dígitos escritos a mano](benchmarks/mlp/mlp_digits/)
con 94.5 % de precisión en 5.3 ms, con 3.4 KB de flash y 0.21 KB de RAM.

## Última actualización

**Última medición en las placas: 16 de diciembre de 2026.** Medimos de nuevo porque las librerías INT8 se volvieron mucho
más rápidas. Los números de arriba salen de estas versiones:

| Software | Versión | Placas |
|---|---|---|
| SYMBEX-1 (`lib_symbex`) | commit [`960d27e`](https://github.com/Eden-sudo/Symbex-1/commit/960d27e), 16 de diciembre de 2026 | todas |
| TensorFlow Lite Micro | esp-tflite-micro 1.4.1 con ESP-NN 1.6.0 | ESP32, ESP32-S3 |
| ESP-DL | 3.3.16 y 3.3.17 | ESP32, ESP32-S3 |
| ESP-IDF | 6.1.0 (PlatformIO espressif32 7.1.3) | ESP32, ESP32-S3 |

- SYMBEX-1 todavía no tiene una versión numerada. Ese commit es el motor al terminar las mediciones de diciembre; algunos
  números se tomaron días antes, con commits anteriores.
- También probamos esp-tflite-micro 1.4.4 en ResNet-8: el tiempo cambió menos de 1 %.
- Un número de arriba es más antiguo: el de SYMBEX en ResNet-8 en el ESP32-S3 es de noviembre de 2026. Lo comprobamos el 15
  de diciembre y quedó dentro del 3 %.
- En la Pico 2, parte del lado INT8 sigue siendo de noviembre de 2026; [Resultados](docs/es/results.md) dice cuál.

## ¿Te conviene?

Las redes binarias no reemplazan a INT8: cambian precisión por velocidad y tamaño.

| Lo binario conviene | INT8 es la mejor opción |
|---|---|
| El modelo INT8 no cabe o es muy lento | Cada punto de precisión importa |
| Detección y preguntas de sí o no: ¿hay alguien? | Muchas clases que difieren en detalles finos, como fotos |
| Hay poca flash: estos modelos son de 4 a 8 veces más pequeños | El modelo ya cabe y ya es bastante rápido |

## Pruébalo

**En tu PC** (Python y gcc). Entrena una red binaria pequeña que lee dígitos escritos a mano, pásala a C y compruébala:

```
pip install -r requirements.txt
cd benchmarks/mlp/mlp_digits
python digits_symbex.py
```

Tardó unos 20 segundos en una laptop con GPU. Busca `EXACTNESS : 100.00%`: el C da las mismas respuestas que la
simulación.

**En una placa.** Desde la raíz del repositorio, graba el ejemplo; tiene que imprimir `8/8 equal to the PC simulation`:

```
cd Symbex1_PIO
pio run -t upload && pio device monitor -b 115200
```

Para usarlo con tu propia red:

1. **Descríbela** en un `symbex.toml`: la red, los datos y los límites del chip
   ([ejemplo con todas las opciones](tools/configs/example.toml)).
2. **Ejecuta el compilador**, el [CDT](docs/es/cdt.md): entrena, escribe el header de C y lo comprueba.
3. **Agrega [`lib_symbex`](Symbex1_PIO/lib/lib_symbex/) y el header** a tu firmware, y llama a una función
   ([ejemplo completo](Symbex1_PIO/src/main.cpp)):

   ```c
   #include "model_symbex.h"   // escrito por el CDT

   int cls = symbex_mlp_infer(input);   // la misma llamada para todas las redes
   ```

**Capas:** densas, convoluciones 1D y 2D, atajos y max pooling. Todavía no: depthwise y recurrentes. El CDT convierte por
sí solo un modelo denso de PyTorch; las redes convolucionales se escriben con las capas binarias de SYMBEX, como en los
[benchmarks](benchmarks/). **Chips:** ESP32, ESP32-S3, Raspberry Pi Pico 2 (los dos núcleos), Arduino Uno y cualquier PC
con un compilador de C.

## Por qué confiar en los números

- **Exacto:** el C en el chip tiene que ser igual a la simulación de la PC en el 100 % de las entradas comprobadas, en
  cada modelo exportado.
- **Justo:** la misma red y el mismo chip en los dos lados, y el INT8 sale de sus herramientas oficiales.
- **Sin trampas:** cada decisión se toma con datos de validación; el conjunto de prueba se usa una sola vez.

Las reglas completas: [metodología](docs/es/methodology.md).

## Para saber más

| Quiero... | Lee |
|---|---|
| entender cómo funciona | [Cómo funciona](docs/es/how-it-works.md) |
| ver todos los resultados y lo que aprendimos | [Resultados](docs/es/results.md) |
| convertir mi propia red | [El CDT](docs/es/cdt.md) |
| usar la librería en C | [La librería](docs/es/library.md) |
| saber por qué es rápido en el ESP32-S3 | [El motor vertical](docs/es/vertical.md) |
| ubicarme en las carpetas | [Documentación](docs/es/README.md#estructura-del-repositorio) |
| contribuir | [CONTRIBUTING.md](CONTRIBUTING.md) (en inglés) |

Las redes binarias no son nuevas: FINN las ejecuta en FPGA, daBNN y Larq en teléfonos, y eBNN, ultracompactBNN y CBin-NN
en microcontroladores. SYMBEX-1 añade el camino completo, desde el entrenamiento hasta una comprobación exacta en varios
chips comerciales.

## Cómo citarlo

Si usas SYMBEX-1, por favor cita este repositorio.

## Colaboradores

- **Carlos Duarte (Edén)**, [Eden-sudo](https://github.com/Eden-sudo): creador y líder.
- **Obed Gonzales**, [Obed0101](https://github.com/Obed0101): tests, método ternario, referencias INT4 / INT2, herramientas del modelo de lenguaje.
- **Abrahan Aparicio**, [abrahandejesusaparicio-code](https://github.com/abrahandejesusaparicio-code): detección de personas, arreglo de la partición de datos, revisión de kernels.

Lo que hizo cada persona, en detalle: [CONTRIBUTORS.es.md](CONTRIBUTORS.es.md).

## Uso de IA

Claude (Anthropic) ayudó con la programación, las pruebas, el análisis de datos y la documentación. Gemini (Google)
ayudó a buscar trabajos relacionados. MendCode hizo revisiones automáticas del código. Los autores
dirigen el diseño y los experimentos y son responsables de los resultados.

## Licencia

SYMBEX-1 es software libre bajo la [licencia Apache 2.0](LICENSE). En resumen (lo que vale es el texto de la licencia):

- Puedes usarlo, modificarlo y compartirlo en cualquier proyecto, también comercial o de código cerrado, sin pedir permiso.
- Si lo distribuyes, o distribuyes un producto o firmware que lo incluye, incluye la licencia y los créditos de
  [NOTICE](NOTICE), conserva los avisos de autoría e indica qué archivos cambiaste.
- Si lo usas en un artículo o una charla, por favor [cítalo](#cómo-citarlo).

Las versiones publicadas antes de este cambio siguen disponibles bajo la GNU AGPL-3.0. La carpeta
[`llama2c`](benchmarks/experiments/tiny_llm/chip_l2c/llama2c/) no es nuestra y conserva su propia licencia MIT.

Versión en inglés: [README.md](README.md)
