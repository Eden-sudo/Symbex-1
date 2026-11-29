# Propuesta: futuros recursos para aprender SYMBEX y revisión de PR

Esta es una propuesta para discutir, no una norma aprobada. La prioridad inmediata es la presentación actual; las
ideas siguientes pueden considerarse después. Las [reglas de contribución](../CONTRIBUTING.md) siguen vigentes hasta
que el equipo acuerde cambiarlas.

## Skills opcionales para usuarios de SYMBEX

El PR #39 propuso un roadmap y skills para el equipo. La intención es ofrecer más adelante recetas cortas, opcionales
y auditables para aprender y usar SYMBEX: por ejemplo, entrenar un modelo, reproducir un benchmark o investigar una
mejora de velocidad. Deben referirse a scripts y evidencias existentes y explicar sus límites; no sustituyen la
comprensión, las pruebas ni la libertad de usar otras herramientas. El equipo puede decidir si ofrecerlas, dónde
alojarlas y cómo mantenerlas. Un roadmap podría documentar trabajo futuro sin hacerlo una prioridad inmediata. Los
logbooks y descripciones de PR existentes pueden seguir registrando la investigación.

Esta propuesta no requiere memoria compartida de agentes, archivos de configuración o coordinación, skills
obligatorios ni una forma particular de programar. Cada contribuyente elige sus herramientas locales. No pide a
nadie detener su trabajo ni resuelve o exige fusionar el #39 tal como está.

Ejemplos para aprender, no normas para copiar sin adaptar:

- [Hugging Face Skills](https://github.com/huggingface/skills) ofrece skills reutilizables opcionales para tareas de
  aprendizaje automático en un repositorio separado, incluidos entrenamiento, datos y evaluación.
- [Anthropic Skills](https://github.com/anthropics/skills) ofrece ejemplos de skills para aprender y experimentar. Su
  documentación recomienda probarlos antes de depender de ellos para tareas críticas.

## Capacidad de revisión sin límite fijo de PR abiertos

Proponemos discutir una alternativa al límite actual de cinco PR abiertos: una cola visible con trabajo en borrador,
listo o bloqueado, priorizada según la capacidad real de revisión y CI del equipo. Más PR abiertos no significa que
haya automáticamente más revisores. Mantener cada cambio enfocado y manejable; no agrupar trabajo sin relación en un
PR gigante. El límite actual sigue vigente hasta que el equipo acuerde otra cosa.

Un **commit** registra una versión de los cambios; una rama puede tener muchos commits. Un **pull request** propone
integrar una rama en otra y puede contener uno o muchos commits. Una **pila** divide trabajo dependiente en varios
PR, normalmente apuntando cada capa a la rama anterior para facilitar la revisión de sus propios cambios. Un PR que
apunta a `master` muestra en cambio todos los ancestros sin fusionar. Las pilas necesitan un orden de integración
acordado, pruebas adecuadas y revisión del conjunto.

Los PR independientes pueden apuntar a `master` y compartir una vista general con las revisiones exactas, propósito,
dependencias, orden de lectura y pruebas. Un revisor o agente puede reutilizar ese contexto y examinar lo cambiado
desde una revisión anterior, reduciendo repeticiones y potencialmente tokens. Un resumen no es una revisión: hay
que examinar cada diff distinto, sus interacciones y el resultado integrado, y ejecutar las pruebas exigidas.

La [guía de PyTorch](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md#keep-pr-stacks-small) documenta
pilas de PR y limita su tamaño por el coste compartido de CI. La [guía de Hugging Face Transformers](https://github.com/huggingface/transformers/blob/main/CONTRIBUTING.md)
pide comprobar el trabajo existente y verificar pruebas. Estos proyectos tienen recursos y condiciones diferentes;
ninguno de estos ejemplos demuestra que todos deban usar el mismo límite o política de pilas.
