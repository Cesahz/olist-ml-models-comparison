# Misión 2: Análisis de Sentimientos — Documentación Completa

## Resumen ejecutivo

Este notebook clasifica reviews de Olist como positivas o negativas usando NLP en portugués, comparando Naive Bayes (variante Complement) y SVM (Linear). El resultado final (SVM, F1 macro test = 0.90, accuracy = 0.92) es notablemente más fuerte que el de Misión 1, y la razón de fondo es tan importante como el número: acá el texto lo escribió la misma persona que puso la calificación, así que la señal que se busca predecir está prácticamente contenida en el propio input — un contraste conceptual clave con Misión 1, donde la señal más importante era información que el dataset directamente no exponía.

---

## 1. El problema: construir un target que no existe

No hay columna de "sentimiento" en el dataset — se construye a partir de `review_score` (1 a 5 estrellas).

**Definición del target:**
- **Positivo (1):** `review_score` 4 o 5
- **Negativo (0):** `review_score` 1 o 2
- **3 estrellas:** descartadas del entrenamiento (ver sección 2.2 para el razonamiento completo)

**Filtro de entrada:** solo se usan reviews con `review_comment_message` no nulo — de 99,224 reviews totales, solo 40,977 tienen texto real (58.7% son nulas, dato que ya se sabía del overview general del dataset).

---

## 2. Decisiones de diseño del target

### 2.1 Por qué no se usó accuracy como métrica principal

El balance de clases quedó en 70.9% positivo / 29.1% negativo. Con ese desbalance, un modelo que "adivina siempre positivo" ya saca ~71% de accuracy sin aprender nada — por eso se reportó **precision, recall y F1 por clase**, no accuracy sola.

### 2.2 El debate del 3 (por qué no se "usa para fortalecer ambas clases")

Se consideró la idea de usar las reviews de 3 estrellas para "reforzar ambas clases" en vez de descartarlas. Esto **no es técnicamente válido**: un ejemplo de entrenamiento necesita una única etiqueta. Duplicar una review de 3 estrellas como ejemplo positivo Y negativo simultáneamente no es "dejarle decidir al algoritmo" — es darle al modelo dos etiquetas contradictorias para el mismo input, lo cual solo agrega ruido a la frontera de decisión, sin aportar señal real.

**La alternativa técnicamente correcta que sí aprovecha esos datos** es convertir el problema en **clasificación de 3 clases** (negativo/neutral/positivo), donde el 3 se convierte en su propia categoría real en vez de descartarse o duplicarse. Esto se evaluó como opción válida, pero se decidió **no implementarla** por dos razones: (1) es lo que pide la consigna original del challenge (positivo/negativo), y (2) agrega complejidad de reporte (F1 por 3 clases en vez de 2) que no se justificaba dado el tiempo disponible. Se documenta la alternativa para que quede claro que la decisión fue de alcance, no de desconocimiento.

**Resultado del filtro:** 40,977 → 37,420 filas (se descartan las de 3 estrellas).

---

## 3. Limpieza de texto — la parte más densa técnicamente

### 3.1 Por qué el preprocesamiento de texto es distinto a limpiar datos tabulares

El texto de reviews reales viene "sucio": saltos de línea pegados, símbolos de moneda, mayúsculas inconsistentes, errores de tipeo, variantes gramaticales de una misma palabra. Antes de vectorizar, hay que reducir ese ruido sin perder la señal de sentimiento.

### 3.2 La función de limpieza, paso a paso

1. **Minúsculas** — "Ótimo" y "ótimo" deben ser la misma palabra.
2. **Sacar URLs y saltos de línea** — ruido de texto pegado de otro lugar.
3. **Sacar valores monetarios** (patrones tipo `R$ 50,00`) — no aportan sentimiento y quedarían como tokens sueltos raros.
4. **Quedarse solo con letras** (conservando tildes: `à-ÿ`) — números y símbolos se descartan, pero las tildes se preservan porque en portugués cambian el significado de la palabra.
5. **Stopwords en portugués, sacando negaciones** — la decisión más delicada de toda la misión (ver 3.3).
6. **Stemming con `RSLPStemmer`** — reduce variantes de una misma raíz (ver sección 8.1).
7. **Descartar palabras de 2 letras o menos** — ruido residual (conectores sueltos, errores de tipeo).

### 3.3 El manejo de negaciones — por qué es la decisión más importante de la limpieza

Las listas estándar de stopwords en portugués incluyen palabras como `não`, `nunca`, `nem`, `jamais` — que son justamente las palabras que **invierten el sentido** de una frase. Si se aplica la lista de stopwords sin modificar, `"não gostei"` (no me gustó) se convierte en `"gostei"` (me gustó) después de la limpieza — el sentimiento se invierte por completo.

**Solución:** se construyó un set explícito de negaciones (`nao, não, nem, nunca, jamais, nenhum, nenhuma, tampouco`) y se excluyó de la lista de stopwords **antes** de aplicarla.

**Esto no fue una suposición sin verificar** — se probó específicamente sobre 3 reviews reales que contenían negaciones, confirmando que `não` sobrevivía intacto en el texto limpio. El impacto real: 8,244 de 37,420 filas (~22%) contenían alguna negación — si el manejo hubiera fallado, casi un cuarto del dataset habría perdido información de sentimiento genuina, de forma silenciosa e invisible hasta la entrega.

### 3.4 Verificación antes de aplicar a todo el dataset

Antes de correr la limpieza sobre las 37,420 filas, se probó sobre 5 ejemplos reales y se revisó manualmente el resultado — confirmando que los stems tenían sentido (`vendedor→vend`, `entrega→entreg`) y que las stopwords se sacaban correctamente sin destruir el contenido.

**Resultado tras aplicar la limpieza completa:** 363 filas (0.97%) quedaron con texto vacío (reviews que eran solo puntuación o emojis sin contenido léxico) — se descartaron. **Dataset final: 37,057 filas.**

---

## 4. Pipeline de modelado

### 4.1 Split estratificado — por qué acá sí y en Misión 1 no

En Misión 1 (regresión, target continuo) no aplicaba estratificación. Acá sí: con 71/29 de desbalance, un split aleatorio simple podría por azar dejar proporciones distintas en train y test. `stratify=y` fuerza que ambos conjuntos mantengan la misma proporción del dataset completo. Split: 80/20 → train 29,645 filas, test 7,412 filas.

### 4.2 TF-IDF — por qué se ajusta solo en train

El vectorizador aprende su vocabulario y las frecuencias de cada término **únicamente del training set**. Si se ajustara sobre el dataset completo antes de dividir, el vocabulario del test set se filtraría al entrenamiento — el mismo principio de leakage que en Misión 1, aplicado a texto. Configuración: `max_features=5000, min_df=3` (limita el vocabulario a las 5000 palabras más relevantes que aparecen en al menos 3 documentos, evitando una matriz demasiado dispersa con términos raros de una sola aparición).

### 4.3 Manejo del desbalance de clases — distinto por modelo

El desbalance 71/29 es real pero moderado (no como el 97/3 de Churn), así que no hizo falta algo agresivo como SMOTE. Se manejó distinto según el modelo:

- **SVM:** tiene `class_weight='balanced'` nativo en scikit-learn, se usó directo.
- **Naive Bayes:** `MultinomialNB` no tiene `class_weight`. Se usó **`ComplementNB`** en su lugar — una variante diseñada específicamente para corregir el sesgo hacia la clase mayoritaria en datos desbalanceados, manteniéndose dentro de la familia Naive Bayes que pide la consigna.

### 4.4 Por qué no se usó `GaussianNB` (corrección de un notebook externo)

Al revisar un notebook votado de Kaggle sobre este mismo dataset, se encontró que usaba `GaussianNB`. Esto es un **error técnico**, no una diferencia de estilo: `GaussianNB` asume que las features siguen una distribución normal continua, pero TF-IDF/CountVectorizer generan matrices dispersas de frecuencias no negativas, que no cumplen ese supuesto. Para texto vectorizado, el estándar correcto es `MultinomialNB` o, con desbalance, `ComplementNB`.

### 4.5 Por qué `LinearSVC` y no `SVC` con kernel

Con texto vectorizado (miles de dimensiones dispersas, decenas de miles de filas), un kernel no lineal es innecesariamente costoso y lento de entrenar. `LinearSVC` es el estándar en NLP para este volumen de datos — sigue siendo SVM (familia de máquinas de vector soporte con margen máximo), solo que optimizado para el caso lineal de alta dimensionalidad.

---

## 5. Resultados

### 5.1 Métricas comparadas

| Modelo | F1 macro train | F1 macro test | Accuracy test |
|---|---|---|---|
| Naive Bayes (Complement) | 0.89 | 0.88 | 0.90 |
| **SVM (Linear)** | 0.93 | **0.90** | **0.92** |

Los gaps train-test son chicos en ambos modelos (0.01 y 0.03) — sin señal de overfitting fuerte, muy distinto al escenario de Misión 1 con árboles sin restricción.

### 5.2 Matriz de confusión (test)

| | NB - correctos | NB - errores | SVM - correctos | SVM - errores |
|---|---|---|---|---|
| Negativo | 2,036 | 138 falsos positivos | 1,993 | 181 falsos positivos |
| Positivo | 4,605 | 633 falsos negativos | 4,793 | 445 falsos negativos |

SVM comete menos errores totales (626 vs 771) y en particular "pierde" menos reviews positivas mal clasificadas como negativas.

### 5.3 Precision vs. recall en la clase negativa — lectura de negocio, no solo técnica

En ambos modelos, la clase negativa tiene **recall alto pero precision más baja** (SVM test: recall 0.92, precision 0.82) — efecto esperable de `class_weight='balanced'`, que prioriza no dejar pasar casos de la clase minoritaria a costa de algunos falsos positivos. Esto tiene sentido de negocio: para una empresa de e-commerce, el costo de revisar una review marcada erróneamente como negativa es bajo, pero el costo de que un cliente genuinamente enojado pase desapercibido es alto. El modelo terminó comportándose de la forma que conviene al negocio sin que se lo forzara explícitamente en esa dirección.

### 5.4 Wordcloud — validación cruzada con Misión 1

Los términos más frecuentes en reviews **positivas**: `praz`, `ant`, `entreg`, `rápid` (antes del plazo, entrega rápida). En reviews **negativas**: `não`, `receb`, `cancel`, `falt`, `aguard`, `defeit` (no recibí, cancelado, falta, esperando, defecto).

**Conexión importante entre misiones:** el sentimiento del cliente está dominado por **tiempo de entrega**, no por calidad de producto en sí. Esto valida con texto real de clientes lo que en Misión 1 solo se pudo inferir matemáticamente (que el tiempo de entrega es central para la satisfacción del cliente en Olist) — las dos misiones se refuerzan mutuamente en la narrativa.

**Detalle metodológico honesto:** el término `lannist` (nombre de un vendedor) apareció entre los más frecuentes en ambas nubes — esto es un artefacto de que ese vendedor tiene volumen desproporcionado de reviews en la muestra, no un patrón de sentimiento generalizable. Se documentó así para no sobre-interpretarlo.

---

## 6. Qué se adoptó y qué se descartó de un notebook externo de Kaggle

Se analizó un notebook votado sobre este mismo dataset (vía resumen de otra IA) con criterio crítico, no copiando directo:

**Adoptado:**
- `RSLPStemmer` de nltk (stemmer específico para portugués).
- Enfoque de limpieza con regex antes de vectorizar (URLs, saltos de línea, símbolos de moneda).
- La idea de manejar negaciones por separado (aunque el resumen la mencionaba de pasada, se convirtió en la decisión central de la limpieza).

**Corregido (no copiado tal cual):**
- `GaussianNB` → `MultinomialNB`/`ComplementNB` (error técnico del notebook original).

**Descartado (no aplica a esta misión):**
- `folium` (mapas geoespaciales) — no relevante para clasificación de texto.
- Análisis de hábitos de compra generales (día de semana, franja horaria de compra) — pertenece a un EDA general del dataset, no a sentimiento de reviews.
- `LogisticRegression` y `lightgbm` como modelos — la consigna del challenge pide específicamente Naive Bayes y SVM.

---

## 7. Limitaciones conocidas

- El target es un proxy (`review_score` binarizado), no una etiqueta de sentimiento anotada manualmente — asume que la calificación numérica refleja fielmente el tono del texto, lo cual es razonable pero no perfecto.
- Las reviews de 3 estrellas (zona genuinamente ambigua) se excluyeron del entrenamiento y de la evaluación — el modelo nunca fue puesto a prueba en esa franja.
- El desbalance de clases se manejó con pesos, no con sobremuestreo (SMOTE) ni submuestreo — se consideró innecesario dado que el desbalance (71/29) no era tan extremo.
- El vocabulario se limitó a 5000 términos (`max_features`) — términos raros pero potencialmente informativos quedaron fuera.

---

## 8. Para memorizar y entender profundo

### 8.1 Stemming — cómo funciona y su diferencia con lematización

El stemming es un algoritmo **basado en reglas** (no en diccionario ni en IA) que corta sufijos de una palabra según patrones gramaticales del idioma, hasta llegar a una raíz aproximada — que no necesariamente es una palabra real. Ejemplo: `"entregando"`, `"entregou"`, `"entrega"` → todas reducidas a algo como `"entreg"`.

**Diferencia con lematización:** la lematización sí busca la forma canónica real de la palabra en el diccionario (ej. "corriendo" → "correr"), típicamente usando un modelo lingüístico más pesado. El stemming es más rápido y más simple, a costa de precisión lingüística — para clasificación de sentimiento con vocabulario informal, el stemming suele ser suficiente porque lo que importa es agrupar variantes, no la corrección gramatical perfecta.

**Pregunta que te pueden hacer:** *"¿Por qué no lematización en vez de stemming?"* — lematización requiere recursos lingüísticos más pesados (diccionarios, a veces contexto gramatical) y para este volumen de reviews cortas e informales, el beneficio marginal no justifica la complejidad extra; el stemming ya resuelve el problema principal (agrupar variantes de una raíz).

### 8.2 TF-IDF — qué mide y por qué no es solo "contar palabras"

TF-IDF (Term Frequency - Inverse Document Frequency) pondera cada palabra en un documento por dos factores:
- **TF (frecuencia en el documento):** cuántas veces aparece la palabra en esa review específica.
- **IDF (frecuencia inversa en el corpus):** penaliza palabras que aparecen en casi todos los documentos (poco informativas para diferenciar) y premia palabras que aparecen en pocos documentos (más distintivas).

El resultado es una matriz donde cada review es un vector numérico, y cada dimensión es una palabra del vocabulario, con un peso que refleja tanto "qué tan presente está" como "qué tan distintiva es".

**Pregunta que te pueden hacer:** *"¿Por qué no usar simplemente conteo de palabras (CountVectorizer)?"* — porque palabras muy comunes (como "produto", que aparece en casi toda review de e-commerce) tendrían el mismo peso que palabras genuinamente distintivas de sentimiento; TF-IDF reduce el peso de lo omnipresente y resalta lo específico.

### 8.3 Por qué `ComplementNB` corrige el sesgo hacia la clase mayoritaria

Naive Bayes clásico (`MultinomialNB`) estima la probabilidad de cada clase basándose en las frecuencias de palabras **dentro de esa clase**. Con clases desbalanceadas, la clase mayoritaria tiene estadísticas más "robustas" (más ejemplos), lo que sesga las predicciones hacia ella. `ComplementNB` invierte el enfoque: para cada clase, calcula estadísticas usando los datos de **todas las demás clases** (el "complemento"), lo que compensa naturalmente el desbalance sin necesitar remuestreo de datos.

### 8.4 Precision vs. recall — la tensión central de cualquier clasificador

- **Precision:** de todo lo que el modelo etiquetó como "negativo", ¿qué porcentaje realmente lo era? (mide falsos positivos)
- **Recall:** de todo lo que realmente era "negativo", ¿qué porcentaje el modelo detectó? (mide falsos negativos)
- **F1:** media armónica de ambas — penaliza fuerte si una de las dos es muy baja, aunque la otra sea alta.

**Por qué "accuracy" sola puede mentir con clases desbalanceadas:** con 71% positivo, predecir siempre "positivo" da 71% de accuracy sin haber aprendido nada — por eso se reportó F1 por clase (`macro avg`, que promedia sin ponderar por tamaño de clase, dándole igual peso a la clase minoritaria).

**Pregunta que te pueden hacer:** *"¿Por qué el modelo tiene recall alto pero precision más baja en la clase negativa?"* — porque `class_weight='balanced'` le dice al modelo que penalice más fuerte los errores en la clase minoritaria durante el entrenamiento, lo que lo hace más "agresivo" detectando negativos (alto recall) a costa de marcar algunos falsos positivos (precision más baja) — una decisión de diseño, no un accidente.

### 8.5 Por qué esta misión tiene mejor resultado que Misión 1 — el concepto más importante para conectar ambas

No es que SVM sea "mejor algoritmo" que Gradient Boosting en términos absolutos. Es que la **relación entre feature y target es estructuralmente distinta**:

- En Misión 1, se intenta predecir un evento futuro (tiempo de entrega) a partir de información parcial y externa al evento — la mayoría de la varianza real vive en información que el dataset no expone.
- En Misión 2, el texto y la calificación fueron generados por la **misma persona en el mismo momento** — la señal que se busca predecir está, en gran medida, ya contenida en el propio input.

**Pregunta que te pueden hacer:** *"¿Cómo sabés que no es solo que elegiste mejores modelos acá?"* — porque ambos modelos (NB y SVM) generalizan bien (gaps train-test chicos), y el propio wordcloud confirma que el texto contiene marcadores de sentimiento directos y explícitos ("não", "cancel", "ótim") — no hace falta un modelo sofisticado para capturar una señal que está casi a flor de piel en el input.
