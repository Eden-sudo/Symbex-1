# El motor vertical: ResNet-8 en 6.0 ms en el ESP32-S3

*[Read in English](../en/vertical.md)*

El motor vertical es una segunda forma de ejecutar las redes convolucionales binarias de SYMBEX-1 (`layers/conv/symbex_bool`).
Ejecuta **la misma red exportada, con los mismos datos en flash y los mismos bits de salida**, pero invierte los bucles:
en lugar de contar los bits de una ventana a la vez, cuenta **128 ventanas a la vez**, un bit de cada una en un registro de
128 bits. En el ESP32-S3, esto utiliza la unidad SIMD PIE para lo que hace mejor (128 bits de lógica). Con la receta actual
de ResNet-8 (un stem int8 y un clasificador int8 con pooling, todas las demás capas binarias; 76.68 ± 0.34 % en el conjunto de test)
se ejecuta en **9.69 ms con los pesos en flash: 3.3× más rápido que el motor estándar, 3.2× más rápido que TensorFlow Lite
Micro INT8 y 1.54× más rápido que ESP-DL INT8 de Espressif**. Dos modos opcionales construyen las listas de planos y umbrales del
motor una vez en RAM al inicio: **compacto** (7.10 ms, 137.9 KB de RAM) y **preparado** (**6.01 ms**, 216.9 KB:
5.2× más rápido que TFLite Micro, 2.49× más rápido que ESP-DL). Lo elige quien despliega la red.

> [!NOTE]
> Esta página usa la red *mixta* (primera capa y clasificador en int8). Las demás páginas muestran la ResNet-8
> **totalmente binaria** (entrada en termómetro, todas las capas binarias, 71.28 ± 0.81 %) como línea base. En el S3,
> con los pesos en flash (3 semillas): vertical 10.36 ms (62.6 KB de RAM, 3.0× TFLite Micro, 1.44× ESP-DL), compacto
> 7.70 ms (150.8 KB), preparado 6.44 ms (238.0 KB, 4.9× / 2.32×); motor estándar 39.19 ms (0.80×, TFLite más rápido).
> En el ESP32 clásico: vertical 50.47 ms, compacto 44.94 ms (2.67×). Ver [Resultados](results.md).

En el S3, el motor vertical es lo que hace que SYMBEX sea más rápido que INT8: desde ESP-NN 1.6.0, TFLite Micro ejecuta ResNet-8 en
31.28 ms y el motor estándar de SYMBEX (32.33 ms) solo empata con él.

## Resultados

ResNet-8 en CIFAR-10, la forma MLPerf Tiny (16-32-64 canales), receta actual, en el ESP32-S3 a 240 MHz, pesos en flash, diciembre de 2026 (TFLite Micro con ESP-NN 1.6.0, ESP-DL 3.3), mediana de 1000 imágenes, cada imagen **100 % igual a la simulación entera**. SYMBEX: media ± desviación estándar sobre las 3 semillas (42, 43, 44) ([el benchmark](../../benchmarks/conv2d/cnn_cifar_resnet8/README.md)):

| Motor / librería | Pesos en flash | RAM | Flash del modelo |
|---|---|---|---|
| **Motor vertical de SYMBEX, preparado (opcional)** | **6.01 ± 0.01 ms** | 216.9 KB | 29.0 KB |
| **Motor vertical de SYMBEX, compacto (opcional)** | **7.10 ± 0.02 ms** | 137.9 KB | 29.0 KB |
| **Motor vertical de SYMBEX** | **9.69 ± 0.02 ms** | 54.2 KB | 29.0 KB |
| Motor vertical de SYMBEX, baja RAM (`-DSYMBEX_BOOL_VERTICAL_LOW_RAM`) | 10.46 ± 0.01 ms | 45.8 KB | 29.0 KB |
| Motor estándar de SYMBEX | 32.33 ± 0.00 ms | 15.2 KB | 29.0 KB |
| ESP-DL INT8 | 14.94 ms | 70.6 KB | 92.0 KB |
| TFLite Micro INT8 (ESP-NN 1.6.0) | 31.28 ms (26.53 ms con los pesos en RAM) | 102.2 KB | 96.2 KB |

- Con los pesos en flash, el despliegue que todos usan, el motor vertical predeterminado es **1.54× más rápido que ESP-DL** con menos RAM (54.2 contra 70.6 KB), y 3.2× más rápido que TFLite Micro. La compilación de poca RAM (los planos desplazados construidos unos pocos tiles a la vez) mantiene 1.43× sobre ESP-DL con 45.8 KB.
- La precisión no cambia con el motor (mismos bits): 76.68 ± 0.34 % contra 86.97 % para el modelo INT8 de MLPerf y 86.52 % para ESP-DL.
- La detección de personas FOMO (anchuras de mapa 96 → 48 → 24 → 12) también se ejecuta en él: 49.45 ms, 2.56× más rápido que TFLite Micro y 1.22× más rápido que ESP-DL ([Cómo usarlo](#cómo-usarlo)).

**Noviembre de 2026, la receta completamente binaria** (entrada termómetro, cada capa binaria, 71.3 % en el conjunto de test; TFLite Micro con el ESP-NN de ese mes, ESP-DL de una comprobación rápida de 100 entradas de test). Se conserva como registro de cómo se construyó el motor; las comparaciones de arriba la reemplazan:

| Motor / librería | Pesos en flash | Pesos en RAM | RAM (pesos en flash) | Flash del modelo |
|---|---|---|---|---|
| Motor vertical de SYMBEX, preparado (opcional) | 6.44 ± 0.02 ms | 6.44 ± 0.02 ms | 238.0 KB | 24.3 KB |
| Motor vertical de SYMBEX, compacto (opcional) | 7.70 ± 0.05 ms | 7.70 ± 0.05 ms | 150.8 KB | 24.3 KB |
| Motor vertical de SYMBEX | 10.36 ± 0.05 ms | 10.36 ± 0.05 ms | 62.6 KB | 24.3 KB |
| Motor estándar de SYMBEX | 39.19 ms | — | 14.8 KB | 24.3 KB |
| ESP-DL INT8 (comprobación rápida, 2 nov) | 14.8 ms | 9.8 ms (147 KB de RAM) | no registrado | — |
| TFLite Micro INT8 (ESP-NN antes de 1.6.0) | 52.0 ms | — | 80.5 KB | 96.2 KB |

- SYMBEX no se vuelve más rápido con sus pesos en RAM: sus 24 KB de pesos ya quedan en la caché de datos. La columna de RAM está con los pesos en flash; con ellos en RAM se añaden 24 KB (87.0, 175.1 y 262.4 KB).

Tiempo por paso en el chip (semilla 42, pesos en flash, `swar`, 1000 imágenes; medido antes del ajuste que llevó los totales de 11.09 a 10.36 ms y de 7.36 a 6.44 ms; la tabla de ajuste mide 300 imágenes, por lo que su "antes" es 11.02 ms):

| Paso | Estándar | Vertical | Aceleración | Vertical, preparado |
|---|---|---|---|---|
| termómetro + stem 24→16, 32×32 | 7.84 ms | 2.09 ms | 3.8× | 1.72 ms |
| bloque 0: conv 16→16, 32×32 | 7.73 ms | 1.29 ms | 6.0× | 1.01 ms |
| bloque 1: conv 16→16, 32×32 | 7.73 ms | 1.29 ms | 6.0× | 1.01 ms |
| bloque 2: conv 16→32, stride 2, + OR pool + 1×1 | 5.40 ms | 1.15 ms | 4.7× | 0.83 ms |
| bloque 3: conv 32→32, 16×16 | 4.28 ms | 1.23 ms | 3.5× | 0.69 ms |
| bloque 4: conv 32→64, stride 2, + OR pool + 1×1 | 3.01 ms | 1.71 ms | 1.8× | 1.00 ms |
| bloque 5: conv 64→64, 8×8 | 3.13 ms | 2.17 ms | 1.4× | 0.95 ms |
| clasificador | 0.06 ms | 0.17 ms | 0.35× | 0.16 ms |
| **total** | **39.19 ms** | **11.09 ms** | **3.5×** | **7.36 ms** |

Los mapas grandes ganan más: un registro mantiene 128 píxeles de salida, y un mapa 8×8 tiene solo 64. El clasificador es más lento porque el mapa final se convierte de planos de vuelta al diseño estándar primero. El modo preparado ahorra el tiempo gastado construyendo cada lista de planos de salida y umbrales en el chip, la mayoría de él en los bloques 8×8 y 16×16, donde cada lista se usa para pocos tiles.

## La fórmula

Una capa totalmente binaria calcula, para cada píxel de salida y canal de salida `o`
([Cómo funciona](how-it-works.md), sección 2):

$$\text{raw} = (\text{bits iguales}) - (\text{bits distintos}) \quad\text{sobre la parte de la ventana dentro de la imagen}, \qquad
\text{out} = \text{raw} \ge T_o$$

Con `n` los bits válidos de la ventana, `pcx` los bits de la ventana que valen 1, `pw` los pesos que valen 1 en las
posiciones válidas, y `cnt` las posiciones donde ambos valen 1, los bits distintos son `d = pcx + pw − 2·cnt`, así que

$$\text{raw} = n - 2d = n - 2\,\text{pcx} - 2\,\text{pw} + 4\,\text{cnt} \ge T_o
\;\Longleftrightarrow\; 2\,\text{cnt} - \text{pcx} \ge \frac{T_o + 2\,\text{pw} - n}{2}$$

El lado izquierdo es un entero, así que la condición es exactamente

$$\boxed{\,2\,\text{cnt} - \text{pcx} \ge E, \qquad E = \left\lceil \frac{T_o + 2\,\text{pw} - n}{2} \right\rceil\,}$$

- `cnt` depende de la entrada y de los pesos: es **el único conteo por canal de salida**.
- `pcx` depende solo de la entrada: se cuenta **una vez por píxel**, compartido por todos los canales de salida.
- `E` depende de los pesos y de qué píxeles del kernel caen dentro de la imagen (`pw` y `n`), no de la entrada: se
  calcula una vez por canal de salida y **tipo de borde** (abajo), cuando empieza la capa.

`E` se recorta a `[−K, K + 1]` (`K = k·k·C_in`), lo que conserva todos los resultados: por debajo de `−K` la salida
siempre es 1, por encima de `K` siempre es 0.

## La nueva lógica de inferencia

El motor estándar trabaja **en horizontal**: para un píxel de salida copia la ventana a un buffer y luego cuenta sus bits
contra la fila de pesos de cada canal de salida. El motor vertical trabaja **en vertical** (bit-sliced): un **plano** de
128 bits guarda un bit de 128 píxeles de salida, y los conteos también se guardan como planos (plano `i` = bit `i` del
conteo de los 128 píxeles).

```mermaid
flowchart LR
    A["mapa de entrada<br/>(un plano por canal)"] --> B["planos desplazados<br/>uno por píxel del kernel × canal"]
    B --> C["pcx: bits de cada ventana<br/>(una vez por píxel)"]
    B --> D["cnt: suma de los planos cuyo<br/>peso es 1 (por canal de salida)"]
    W["pesos de 1 bit (flash)"] --> L["lista de planos<br/>(construida en el chip)"] --> D
    T["umbrales + conteos de pesos (flash)"] --> E["E por tipo de borde"]
    C --> F["2·cnt − pcx ≥ E<br/>128 bits de salida a la vez"]
    D --> F
    E --> F
```

1. **Planos de canal.** Un mapa se guarda como un plano por canal: el bit `p` del plano `c` es el píxel `p` (por filas)
   del canal `c`. Cada plano tiene palabras a cero antes y después, que hacen de relleno con ceros de la convolución.
2. **Planos desplazados.** Para cada píxel del kernel `(kh, kw)` y canal de entrada `c`, el plano de `c` se desplaza
   `(kh − 1)·W + (kw − 1)` bits, y se enmascaran los píxeles cuya columna de origen cae fuera de la imagen. Eso da
   `K = k·k·C_in` planos por bloque de 128 píxeles de salida, en el orden de los bits de una fila de pesos
   (`q·C_in + c`). Stride 2: cada plano de entrada se divide primero en sus 4 fases (filas pares/impares × columnas
   pares/impares), y luego los desplazamientos se hacen sobre la malla de salida.
3. **Conteo vertical.** Sumar `N` planos bit a bit se hace con **sumadores carry-save** (Harley-Seal): cada 8 planos
   cuestan 7 sumadores de 5 instrucciones lógicas cada uno y dejan un plano de "ochos", que se vuelve a contar igual. En
   el S3 cada instrucción trabaja sobre 128 píxeles (`ee.andq`, `ee.xorq`, `ee.orq` sobre los registros `q`).
   - `pcx`: la suma de los `K` planos del bloque, una vez por capa y bloque.
   - `cnt` del canal de salida `o`: la suma de **solo los planos cuyo peso es 1**. En lugar de hacer AND de cada plano
     con su peso, el motor recorre una **lista** de esos planos (desplazamientos en bytes), así que un canal de salida
     con `m` pesos a 1 cuesta `m` cargas de plano, no `K`.
4. **Umbral, 128 salidas a la vez.** El bit de salida es el signo de `2·cnt − pcx − E`. El motor suma tres operandos de
   12 bits, bit-sliced: `V = 2·cnt + (2048 − pcx) + (2048 − E)`. Entonces `V = 4096 + (2·cnt − pcx − E)`, y como
   `|2·cnt − pcx − E| < 4096`, **el bit de salida es el bit 12 de V**. Una suma carry-save más una cadena de acarreo lo
   da para los 128 píxeles en unas 110 instrucciones, sin comparaciones ni saltos.
5. **Tipos de borde.** `E` cambia donde la ventana pierde píxeles del kernel en el borde de la imagen. Las filas de salida
   se agrupan según qué filas del kernel caen dentro de la imagen (arriba, en medio, abajo) y las columnas igual, así que
   una capa 3×3 tiene como mucho 3 × 3 = 9 tipos. El operando de umbral de un bloque es el plano del tipo más común,
   corregido con las máscaras de carril de los otros tipos donde su `E` es distinto; los bloques con las mismas máscaras
   lo comparten.

### Qué se calcula en el chip, para que la flash siga pequeña

Los datos exportados no cambian: las mismas filas de pesos de 1 bit, los mismos umbrales y conteos de pesos por píxel
(24 KB para ResNet-8). Los datos extra que necesita el motor se construyen en el chip, mientras corre la capa:

- **Las listas de planos**, a partir de los pesos de 1 bit, un byte (8 pesos) por paso con una tabla de 256 entradas y
  sin saltos (1.5 ms para todas las convs en el estudio por capas). Las listas y umbrales precalculados ocuparían 181 KB
  de flash en lugar de 27 KB, y con la caché fría corrían más lento (14.3 ms para todas las convs, frente a 9.5 ms
  construidos en el chip).
- **Los operandos de umbral** por canal de salida y tipo de borde, a partir de `T_o` y los conteos de pesos.

## Ajuste (3 nov)

Una revisión del código propuso seis cambios. Cada uno se construyó como una variante propia y se midió en el S3
(semilla 42, pesos en flash, 300 imágenes, todas las corridas 100 % exactas) antes de quedarse o descartarse, uno encima
del otro:

| Cambio | Vertical | Preparado | Se queda |
|---|---|---|---|
| antes | 11.02 ms | 7.36 ms | |
| D: `count_finish` limpia solo los planos de conteo que lee el umbral | 10.95 ms | 7.29 ms | sí |
| C2: `shift_plane` desenrollado, cuatro palabras de 32 bits por paso | 10.48 ms | 6.83 ms | sí |
| C1: el clasificador lee los planos finales con `transpose32` en lugar de bit a bit (0.178 → 0.110 ms) | 10.41 ms | 6.78 ms | sí |
| B: los planos de fase del stride 2 comparten el bloque de trabajo con otros buffers | 10.44 ms | 6.79 ms | sí (2.7 KB menos de RAM) |
| C3: tipos de tile calculados una vez (en el init, o en el bloque preparado), no en cada inferencia | **10.34 ms** | **6.40 ms** | sí |
| A: los tiles en el bucle de fuera (buffer de planos desplazados más pequeño) | 10.41 ms | 7.09 ms | no: más lento |

A solo ahorra RAM en capas más anchas que las de ResNet-8 (su mayor buffer de planos desplazados es de 19.5 KB) y obliga
a reconstruir listas y umbrales en cada tile, así que se descartó. El modo compacto vino después de estos cambios; la
librería final, con su rama compacta, mide 10.36 y 6.44 ms (3 semillas, 1000 imágenes).

## Exactitud

El motor vertical se comprueba igual que el estándar:

- `Symbex1_PIO/lib/lib_symbex/tests/run_tests.py` ejecuta redes aleatorias completas (atajos identidad, 1×1 con pool y 1×1, stride 2, todos los
  bordes, umbrales en los extremos) por los dos motores y comprueba **la clase y el mapa final, bit a bit**, en las 6
  configuraciones de HAL, también con AddressSanitizer y UBSan (`--stress`).
- La exportación del CDT compila el header con `-DSYMBEX_BOOL_VERTICAL` y lo compara con la simulación entera
  (2000 imágenes de validación, 100 %).
- En el chip, `chip_test.py --engine vertical` (y `vertical_prepared`, `vertical_compact`) compara cada imagen con la
  simulación (1000 imágenes, 100 % en cada semilla, en flash y en RAM).
- El CDT calcula en Python el tamaño de los bloques preparado y compacto y lo compara con
  `symbex_bool_vertical_prepared_bytes` / `..._compact_bytes` de la librería al validar el header.

## Cómo usarlo

El header de toda red conv totalmente binaria exportada por el CDT admite los dos motores. Compila con
`-DSYMBEX_BOOL_VERTICAL` para usar el vertical (la misma `symbex_mlp_infer`), o mídelo directamente:

```
cd tools
python chip_test.py ../benchmarks/conv2d/cnn_cifar_resnet8/runs/w1_s42 --board s3 --port /dev/ttyACM0 --usb \
    --engine vertical --popcount swar
```

`--popcount swar` deja fuera la tabla de conteo de 64 KB que el motor vertical no usa. En C, el motor es
`symbex_bool_vertical_init` (una vez, sobre un bloque de trabajo alineado a 16 bytes de
`symbex_bool_vertical_work_bytes`) y `symbex_bool_net_run_vertical` (`include/layers/conv/symbex_bool_vertical.h`).

**Modo preparado (opcional, más RAM, más rápido).** Compila con `-DSYMBEX_BOOL_VERTICAL -DSYMBEX_BOOL_VERTICAL_PREPARED`
(o `--engine vertical_prepared` en chip_test.py): el header reserva un segundo bloque y su init construye ahí, una vez,
la lista de planos y los planos de umbral de cada salida a partir de los mismos datos en flash (sin flash extra). En C:
`symbex_bool_vertical_prepared_bytes` da el tamaño y `symbex_bool_vertical_prepare` llena un buffer alineado a 16 bytes
que debe seguir vivo (devuelve -1 y deja el motor como estaba si el buffer es pequeño). La salida es la misma, bit a
bit; los tests de la librería lo comprueban en 400 redes aleatorias.

**Modo compacto (opcional, más o menos la mitad de RAM que el preparado).** Compila con `-DSYMBEX_BOOL_VERTICAL
-DSYMBEX_BOOL_VERTICAL_PREPARED_COMPACT` (o `--engine vertical_compact`). El bloque guarda las listas de planos, pero en
lugar de un plano de umbral por salida y tipo de tile guarda un `E` de 16 bits por salida y tipo de borde, más las
máscaras de carril de cada tipo; los planos de umbral de un canal de salida se reconstruyen con ellos cuando la capa
llega a él. ResNet-8: un bloque de 90 KB en lugar de 179 KB, 7.70 ms en lugar de 6.44 ms. En C:
`symbex_bool_vertical_prepared_compact_bytes` y `symbex_bool_vertical_prepare_compact`, con las mismas reglas que los
del modo preparado.

**Código en RAM (opcional).** `-DSYMBEX_CODE_IN_RAM` (o `--code ram` en chip_test.py) pone los bucles internos del motor
en RAM: `.time_critical` en el RP2350, IRAM en los chips ESP32 (4.9 KB de IRAM en el S3 con ResNet-8; chip_test.py lo suma al total de RAM como `ram.code_in_ram`). En el S3 cambia los
tiempos en un 3 % aproximadamente (receta con stem int8: 9.73 → 9.43 ms por defecto, 6.03 → 5.91 ms preparado, tabla de
abajo); en el Pico 2 quita la dependencia de la caché de flash de 16 KB (ver
[Otros chips](#otros-chips-pico-2-y-el-esp32-clásico)).

Formas que ejecuta (`symbex_bool_vertical_check` dice qué parte de una red no): kernels 1×1 y 3×3; stride 1, o stride 2
con kernel 3×3 y una entrada del doble de la salida; anchos de mapa de hasta 127 cuyo patrón de
columnas se repite en 32 palabras o menos (`w / mcd(w, 32) ≤ 32`; los anchos que dividen 32 van por un camino más rápido;
los bits que pasan de `h·w` quedan a 0); mapas de salida de hasta 32768 píxeles (256 bloques de 128); `k·k·C_in`
múltiplo de 8 y menor que 2048; un termómetro de como mucho 32 bits por píxel. ResNet-8 en CIFAR-10 las cumple todas,
y FOMO también (96 → 48 → 24 → 12 de ancho): en el S3, pesos en flash, 3 semillas, exacto al 100 %, 49.45 ± 0.09 ms frente
a 126.35 del motor estándar (2.56×) y 60.35 de ESP-DL, con 206 KB de RAM (48.40 ± 0.09 ms con los pesos también en RAM,
247 KB; los modos compact y prepared piden 410 / 642 KB y no caben; al ESP32 clásico le faltan 42 KB, así que allí FOMO
sigue en el motor estándar). El stem int8 aún pide un ancho
de salida que divida 32. Las redes 1D corren en el motor estándar.
Los demás chips ejecutan los mismos pasos en C portable (correcto y exacto; la gran aceleración viene de los registros de
128 bits del S3, el Pico 2 está abajo). Las instancias separadas no comparten nada (cada llamada guarda su estado de
conteo en su propia pila y su bloque de trabajo), así que dos redes pueden correr a la vez en dos núcleos, o en dos
tareas (en el S3, dos tareas en un mismo núcleo necesitan además que el RTOS guarde los registros PIE al cambiar de tarea).

## Otros chips: Pico 2 y el ESP32 clásico

El mismo C portable en el Raspberry Pi Pico 2 (RP2350, 150 MHz, palabras de 32 bits en lugar de planos de 128 bits), ResNet-8,
semilla 42, 1000 imágenes, cada una 100 % igual a la simulación (una semilla: un ranking, no un resultado de 3 semillas):

| Núcleo | Motor estándar | Motor vertical | Compacto | Preparado |
|---|---|---|---|---|
| Cortex-M33 | 74.5 ms | 67.9 ms | 59.4 ms | **57.4 ms** |
| Hazard3 (RISC-V) | **56.1 ms** | 69.6 ms | 61.7 ms | 60.1 ms |

- En el M33 el motor vertical gana (1.30× con el modo preparado); en Hazard3 el motor estándar sigue siendo más rápido,
  porque Hazard3 cuenta los bits de una palabra en una instrucción (`cpop`).
- El Pico 2 ejecuta su código desde flash a través de una caché de 16 KB, por lo que donde el vinculador coloca los bucles
  calientes importa: durante la calibración, el mismo motor preparado en Hazard3 midió 60.0, 69.9 o 76.8 ms dependiendo
  solo del diseño del código. Con `-DSYMBEX_CODE_IN_RAM` (`--code ram`) midió 60.0 ms en cada diseño. En esta compilación
  el diseño de flash resulta ser un buen diseño, y el código en RAM da tiempos similares (M33 67.7 / 59.9 / 58.0 ms, Hazard3
  69.0 / 61.8 / 60.2 ms); está ahí para compilaciones donde el diseño es desafortunado.
- La receta más precisa (stem int8 + clasificador int8 con pooling, el `int8stem_pool2` de CDT; 3 semillas, pesos en flash,
  exacto) mantiene el mismo orden. Cortex-M33: estándar 67.77, vertical 66.91, compacto 60.95, preparado **59.12 ms**.
  Hazard3: estándar **57.93**, vertical 71.92, compacto 64.11, preparado 62.66 ms.
- **El ESP32 clásico** (sin registros de 128 bits; la receta más precisa, lut16, pesos en flash, 3 semillas, exacto):
  estándar 62.52 ms (79 KB de RAM), vertical 54.68 ± 0.09 ms (1.14×, 116 KB), compacto **48.57 ± 0.10 ms** (1.29×,
  200 KB). Diciembre 2026 (3 semillas): compacto 48.61 ± 0.10 ms, 2.47× más rápido que TFLite Micro con ESP-NN 1.6.0
  (120.14 ms) y 14.3× más rápido que ESP-DL (692.71 ms). El modo preparado no cabe en su RAM de datos.

## Qué motor en qué chip (16 dic 2026)

Cada tipo de red, cada núcleo, pesos en flash, 3 semillas, cada ejecución 100 % igual a la simulación. El número es la
mejora del motor vertical sobre el estándar (tiempo estándar / tiempo vertical; por debajo de 1× el vertical es más
lento). ResNet-8: la receta más precisa (`int8stem_pool2`), el mejor modo vertical que cabe. MLP: Fashion
784-128-512-10, motor vertical denso. HAR / ECG: el motor vertical 1D, rango entre las redes (HAR min / max10 / max5 /
max, ECG s / m / l) y las dos primeras capas (1 bit o int8).

| Red | ESP32-S3 | ESP32 | Pico 2 Cortex-M33 | Pico 2 Hazard3 |
|---|---|---|---|---|
| ResNet-8 (2D) | **5.38×** (prepared) | **1.29×** (compact) | **1.15×** (prepared) | 0.92× (prepared) |
| MLP (densa) | **1.77×** | **1.23×** | **1.34×** | **1.28×** |
| HAR (1D) | **1.16-2.13×** | 0.92-1.19× | 0.92-1.11× | 0.61-0.85× |
| ECG (1D) | **1.92-2.55×** | 0.92-1.06× | 0.84-0.94× | 0.46-0.75× |

- **El ESP32-S3** (registros PIE de 128 bits, sin popcount): el motor vertical gana en todas las redes.
- **Hazard3** (popcount en una instrucción, `cpop`): el motor estándar gana en todas las convoluciones; solo la capa
  densa gana, porque la forma vertical lee menos bytes de pesos de la flash.
- **El ESP32 clásico y el Cortex-M33:** el vertical gana en ResNet-8 y en el MLP; en 1D gana como mucho 1.19× (redes
  HAR max*) y pierde en ECG y HAR min.
- Regla: vertical en el S3 y para capas densas; para convoluciones fuera del S3, vertical en redes 2D salvo en
  Hazard3, estándar en redes 1D. En RAM la mejora densa fuera del S3 es solo del 3-6 %.
- Datos: ResNet-8 arriba y en [Resultados](results.md); MLP
  `benchmarks/experiments/chip_kernels/results/dense_vertical_whole_fashion/`; HAR / ECG fuera del S3
  `benchmarks/experiments/chip_kernels/results/vertical1d_off_s3/` (252 ejecuciones, `summary.txt`); HAR / ECG en el S3
  `benchmarks/conv1d/*/results/s3/` (`chip_s3_swar_flash_mask_v1d.json` frente a `..._vertical_v1d.json`).

## Coste

- **RAM** (ResNet-8 completamente binaria, noviembre): el bloque de trabajo es de 58 KB (planos desplazados, mapas como planos, contadores), contra 14.8 KB para el motor estándar. Total de RAM medido en el chip: 62.6 KB. La receta actual necesita 54.2 KB (arena de TFLite Micro: 102.2 KB; ESP-DL: 70.6 KB).
- **RAM del modo preparado:** un bloque de 179 KB para ResNet-8 (los umbrales de cada salida y tipo de tile, y las listas de planos), 238 KB en total. **Modo compacto:** un bloque de 90 KB, 151 KB en total. Ambos caben en la RAM interna del ESP32-S3; las placas con menos RAM mantienen el modo por defecto.
- **Flash:** los mismos 24 KB de datos del modelo, más el código del motor.
- **Energía** (medidor de energía por USB, una ejecución de 10 minutos por caso, semilla 42, pesos en flash; [Resultados](results.md#energía-por-inferencia)). La receta más precisa, por imagen:

| Placa | Motor | SYMBEX | TFLite Micro INT8 | Menos energía |
|---|---|---|---|---|
| ESP32-S3 | vertical, por defecto | 7.2 mJ | 47.7 mJ | 6.6× |
| ESP32-S3 | vertical, preparado | 4.5 mJ | 47.7 mJ | 10.5× |
| ESP32 | vertical, compacto | 22.2 mJ | 296 mJ | 13.3× |

El modo preparado usa 1.51× menos energía por imagen que el por defecto con 1.6× la velocidad: leer sus tablas precalculadas cuesta mucho menos que el trabajo que ahorran. La energía de ESP-DL no fue medida. Estas ejecuciones son del 14-15 de noviembre de 2026, contra TFLite Micro con el ESP-NN de ese mes; TFLite Micro es más rápido ahora (31.28 ms en el S3, 120.14 ms en el ESP32), así que las proporciones de "menos energía" contra él serían más pequeñas hoy.

## El stem int8 y el clasificador int8 con pooling (5 nov)

El motor vertical también ejecuta redes con un stem int8 (`stem_i8`: el kernel del motor estándar, su salida convertida en planos de canales con `transpose32`) y con el clasificador int8 con pooling (`pool_head`: ejecutado en el mapa final en HWC, su conteo de planos después de él). Mismos resultados bit a bit (run_tests.py, y la placa). ResNet-8 x1 con Bop, S3, pesos en flash, 3 semillas; estos son los modelos del estudio de brecha de entrenamiento (detalles: benchmarks/experiments/training_gap), no la ejecución del benchmark de la misma receta a través del CDT:

| Red | validación | por defecto | compacto | preparado |
|---|---|---|---|---|
| termómetro + clasificador con pooling | 73.72 % | 10.67 ms | 7.92 ms | 6.74 ms |
| stem int8 + clasificador con pooling | 77.48 % | 13.37 ms | 10.84 ms | 9.78 ms |

El stem int8 tomó 4.5 ms aquí, más que el camino del termómetro (1.9 ms).

**El stem int8 en PIE (6 nov).** La HAL del S3 ahora tiene `symbex_s8_stem3_planes`: las 16 vías de un registro PIE son 16 píxeles de un canal de salida (`ee.vsmulas.s8.qacc`, el peso difundido a cada vía), y sus 16 signos se escriben directamente en el plano de canales: ningún mapa HWC, ningún transpuesto. Ejecuta stems de 3×3 stride-1 con un ancho que es un múltiplo de 16 hasta 128, y rechaza el resto (devuelve −1: el camino portátil se ejecuta, mismos bits). Misma red, 3 semillas × 1000 imágenes, exacto en cada imagen:

| stem int8 + clasificador con pooling | por defecto | compacto | preparado |
|---|---|---|---|
| antes (kernel estándar + transpuesto) | 13.37 ms (52 KB) | 10.84 ms (136 KB) | 9.78 ms (215 KB) |
| planos PIE, código en flash | **9.73 ms** (54 KB) | **7.09 ms** (138 KB) | **6.03 ms** (217 KB) |
| planos PIE, código en RAM (`--code ram`) | 9.43 ms (65 KB) | 6.96 ms (149 KB) | 5.91 ms (228 KB) |

El paso del stem ahora es 0.72 ms (código en RAM). La red x1 más precisa también es la más rápida. En el estudio de brecha de entrenamiento (77.48 % validación, 77.26 % test) es 1.52× más rápida que ESP-DL en flash, y su modo compacto 1.38× más rápido que ESP-DL en RAM. La ejecución del benchmark de la misma receta a través del CDT (`--variant int8stem_pool2`, otros entrenamientos: 76.7 ± 0.3 % test) mide 9.70 / 7.07 / 6.02 ms: 1.53× más rápida que ESP-DL en flash, y compacto 1.39× más rápido que ESP-DL en RAM con menos RAM (138 vs 147 KB). Las otras páginas usan los números del benchmark. `chip_test.py --flash-config fast` (cuádruple flash, cachés más grandes) también se midió: dentro del 0.1 % del por defecto, por lo que las comparaciones mantienen el valor por defecto de ESP-IDF.

## Trabajo futuro

- **ESP-DL con sus pesos en RAM** solo se midió en la comprobación rápida de noviembre (9.8 ms, 147 KB); la comparación de diciembre mantiene ambos lados en flash (la regla de medición). El modo compacto actual de la receta (7.10 ms, 137.9 KB) fue más rápido que ese número con menos RAM.
- **El stem del termómetro** (aproximadamente 2 ms): el termómetro y la transposición en planos (el stem int8 ya está hecho, arriba).
- **El clasificador** (0.110 ms después del cambio C1, contra 0.06 ms en el motor estándar): leer los planos finales directamente en lugar de convertirlos de vuelta.
- **Mapas pequeños** (bloques 4 y 5, 8×8 y 16×16): un registro de 128 píxeles se usa la mitad o menos, y cada lista de planos se usa una vez; empaquetar varios canales de salida por registro lo llenaría.
- **El ESP32 clásico:** un modo entre compacto y preparado que quepa en su RAM de datos.

El estudio capa por capa que llevó a este motor (listas y umbrales precalculados vs en tiempo de ejecución, caché frío y caliente) está en `benchmarks/conv2d/cnn_cifar_resnet8/s3_vertical_layers.py`, con sus resultados en `results/symbex/s3_vertical_layers*.json`.
