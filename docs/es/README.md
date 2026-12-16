# Documentación de SYMBEX-1

*[Read in English](../en/README.md)*

Cómo funciona SYMBEX-1, cómo se usa y qué midió. El [README principal](../../README.es.md) tiene el resumen; estas páginas
entran en los detalles.

| Página | Qué explica |
|---|---|
| [Cómo funciona](how-it-works.md) | Redes binarias, contar bits en vez de multiplicar, plegar todo en umbrales enteros, exactitud bit a bit |
| [CDT](cdt.md) | El compilador: de un modelo de PyTorch a un header de C comprobado, en la PC y en el chip |
| [Librería](library.md) | lib_symbex: las capas, la capa de hardware de cada chip, cómo añadirla a un proyecto |
| [Resultados](results.md) | Todos los benchmarks en un solo lugar: velocidad, flash, precisión y energía frente a INT8, con las gráficas |
| [Metodología](methodology.md) | El estándar de medición: qué se compara contra qué (INT8, INT4 / INT2, otro motor binario), la lista que sigue cada benchmark, cómo repetirlo |
| [El motor vertical](vertical.md) | Contar 128 ventanas a la vez: ResNet-8 en 9.69 ms en el ESP32-S3 (7.10 / 6.01 ms con los modos opcionales compacto / preparado), 3.2-5.2× más rápido que TFLite Micro INT8 y 1.54-2.49× más rápido que ESP-DL; la fórmula y la lógica de inferencia |
| [CDT consciente del hardware (diseño, en inglés)](../en/hardware-aware.md) | Propuesta: un perfil medido en cualquier chip (o la PC / una Raspberry Pi) decide los bordes int8 y el motor; el medio sigue binario |

Los diagramas están escritos en [Mermaid](https://mermaid.js.org/) dentro de las páginas (GitHub los dibuja). Las
gráficas viven en [`assets/`](../assets/) y se generan a partir de los archivos de resultados de los benchmarks, así que
siempre se pueden volver a crear.

## De un vistazo

Redes SYMBEX frente a TensorFlow Lite Micro INT8 con los kernels del fabricante (ESP-NN, CMSIS-NN), la ruta de
despliegue que usa casi todo el mundo, no el INT8 más rápido posible (ver
[Resultados](results.md#qué-tan-rápido-podría-ser-int8)): la misma red en el mismo chip.

La diferencia depende del chip y de qué tan bien lo aprovecha INT8 (diciembre de 2026, librerías actuales, pesos en
flash). En el ESP32 clásico, sin SIMD, SYMBEX es 1.5-9.1× más rápido que TFLite Micro (ResNet-8 2.47×, el MLP 9.1×) y
5.2-16.9× más rápido que ESP-DL de Espressif, y el detector de personas INT8 ni siquiera cabe. En el ESP32-S3, cuya
unidad SIMD acelera INT8, el motor estándar de SYMBEX solo empata con TFLite Micro en ResNet-8 y FOMO; el
[motor vertical](vertical.md) propio del S3 hace a SYMBEX 2.0-5.3× más rápido que TFLite Micro y 1.1-5.1× más rápido
que ESP-DL en todas las redes convolucionales, 1D y 2D (ResNet-8 9.69 ms, 6.01 ms en el modo preparado). Con los pesos
en RAM, la diferencia del MLP se reduce a 1.37×. La energía por inferencia siguió a la velocidad en las mediciones de
noviembre de 2026, frente al TFLite Micro de ese mes ([Resultados](results.md#energía-por-inferencia)). La precisión
está en [Resultados](results.md) y en el README de cada benchmark. Las gráficas se están volviendo a dibujar con los
números de diciembre (`python tools/dev/docs_charts.py`).
