# Misión 3: Recomendaciones Inteligentes — Documentación Completa

## Resumen ejecutivo

Este notebook agrupa productos de Olist en 4 clusters usando K-Means, con PCA para reducir dimensiones y visualizar el resultado. A diferencia de las misiones 1 y 2, acá no hay un target que predecir — es aprendizaje **no supervisado**, y el criterio de éxito es distinto: no se mide con R² o F1, sino con cohesión interna (silhouette score) e interpretabilidad de negocio. El hallazgo metodológico más importante de esta misión es que **la elección de escala y transformación de las features es tan decisiva como la elección del modelo**, algo que no aplicaba de la misma forma en las misiones anteriores.

---

## 1. El problema: por qué se clusterizan productos y no clientes

El challenge original permitía elegir entre agrupar "productos o clientes". La decisión de ir por **productos** se basó en un hallazgo de la Misión 1 (evaluación descartada de Churn): **el 97% de los clientes de Olist compra una sola vez**. Esto significa que casi cualquier feature de comportamiento de cliente (frecuencia de compra, recencia, gasto en el tiempo) tendría prácticamente cero varianza real entre clientes — casi todos tendrían "frecuencia = 1", sin nada que un algoritmo de clustering pueda usar para separar grupos con sentido.

Los productos, en cambio, sí tienen variación real y estable (precio, peso, categoría, volumen de ventas), y además encajan mejor con el ejemplo que da el propio challenge ("compra una cafetera, ¿le sugerís café premium o una motosierra?") — un problema de similitud entre productos, no de comportamiento de clientes.

---

## 2. Pipeline de datos

### 2.1 Agregación de `order_items` por producto

Cada fila de `order_items` es una venta individual. Se agregó por `product_id`:
- `precio_promedio` (promedio de `price`)
- `flete_promedio` (promedio de `freight_value`)
- `veces_vendido` (conteo de ventas — proxy de popularidad)

### 2.2 Merge con `products` y `category_translation`

Se sumó peso, dimensiones y categoría (traducida a inglés) a cada producto. El volumen se calculó multiplicando las tres dimensiones (`largo × alto × ancho`) — mismo criterio de Misión 1: nunca sumar dimensiones directamente, siempre calcular el volumen por fila primero.

**Nulos encontrados:** 2 en peso/volumen, 623 en categoría traducida (~1.89% del total) — proporción chica, se descartaron directo sin investigación adicional (mismo criterio usado en toda la conversación para proporciones menores al 2%).

### 2.3 El problema de escala y asimetría — la decisión técnica central de esta misión

**Por qué esto no aplicaba en Misión 1:** los modelos de árboles dividen el espacio por umbrales, son insensibles a la escala de las variables. **K-Means y PCA sí miden distancia real entre puntos** — si una feature va de 5 a 5,000 y otra de 0.1 a 40, la de números más grandes domina la distancia euclidiana solo por magnitud, no porque sea más importante.

**Verificación de asimetría (antes de decidir la transformación):** se comparó la mediana contra el máximo de cada feature:

| Feature | Mediana | Máximo | Razón máximo/mediana |
|---|---|---|---|
| `precio_promedio` | 79.80 | 6,735.00 | ~84x |
| `flete_promedio` | 16.73 | 409.68 | ~24x |
| `veces_vendido` | 1 | 527 | ~527x |
| `product_weight_g` | 700 | 40,425 | ~58x |
| `volumen_cm3` | 6,859 | 296,208 | ~43x |

Las cinco features tenían cola larga fuerte y sistemática — no un caso aislado como en Misión 1. Es coherente con la naturaleza de un catálogo real (un llavero vs. un refrigerador varían en órdenes de magnitud).

**Por qué `StandardScaler` solo no alcanza:** `StandardScaler` centra (resta la media) y escala (divide por el desvío), pero **no cambia la forma** de la distribución — si está sesgada antes, sigue sesgada después, solo que centrada en 0. Con esa asimetría, K-Means terminaría tratando a los superventas y productos carísimos como outliers aislados, forzando a que los clusters se organicen alrededor de esos extremos en vez de las diferencias reales entre productos típicos.

**Solución aplicada:** `log1p` (log(x+1), soporta ceros sin error matemático) sobre las 5 features, **antes** de `StandardScaler`. Después del log, la media y la mediana quedaron mucho más cercanas en la mayoría de las features (ej. `precio_promedio_log`: media 4.42, mediana 4.39) — señal de que la distribución quedó razonablemente simétrica.

**Nota:** `veces_vendido_log` conservó algo de asimetría incluso después del log (mediana 0.69, correspondiente a productos vendidos 1 sola vez, que siguen siendo mayoría real) — esto no se forzó a desaparecer porque es un patrón genuino del catálogo, no un artefacto de escala.

### 2.4 Peso en cero (mismo patrón que Misión 1)

4 productos con `product_weight_g == 0` — error de carga físicamente imposible, se descartaron. **Dataset final: 32,323 productos.**

### 2.5 Escalado final

`StandardScaler` ajustado sobre las 5 features ya transformadas con log — resultado: matriz `X_escalado` de forma (32,323, 5).

---

## 3. PCA (Análisis de Componentes Principales)

### 3.1 Por qué se verificó la varianza explicada antes de reducir a 2D

Reducir a 2 dimensiones para poder graficar es útil, pero si esas 2 dimensiones capturan poca varianza real, el gráfico resultante sería visualmente prolijo pero engañoso — una simplificación que pierde demasiada información real.

**Varianza explicada por componente (ajustando PCA con las 5 componentes posibles):**

| Componente | Varianza individual | Varianza acumulada |
|---|---|---|
| 1 | 0.527 | 0.527 |
| 2 | 0.201 | 0.728 |
| 3 | 0.131 | 0.858 |
| 4 | 0.096 | 0.954 |
| 5 | 0.046 | 1.000 |

Con 2 componentes se explica el **72.8%** de la varianza total — sólido, aunque no perfecto. Se usó explícitamente esta cifra en las conclusiones para no presentar la visualización 2D como si fuera la realidad completa.

### 3.2 Qué representa cada componente (interpretado después de ver el gráfico de clusters)

- **Componente 1 (52.7%):** eje de "tamaño/magnitud del producto" — separa productos chicos/baratos de grandes/caros. Tiene sentido porque precio, peso y volumen tienden a moverse juntos en un catálogo real.
- **Componente 2 (20.1%):** eje de "popularidad" — independiente del tamaño, separa productos de alta rotación de los de baja rotación.

---

## 4. Elección de K (número de clusters)

### 4.1 Dos métricas, una posible tensión entre ellas

- **Elbow method (inercia):** mide qué tan compactos son los clusters — baja monótonamente al agregar más clusters, así que se busca el punto donde agregar más deja de reducir la inercia de forma sustancial.
- **Silhouette score:** mide qué tan bien separados y cohesivos son los clusters, en una escala donde valores más altos son mejores.

**Resultados completos:**

| K | Inercia | Silhouette |
|---|---|---|
| 2 | 108,088.4 | 0.300 |
| 3 | 90,438.2 | 0.282 |
| 4 | 74,434.5 | 0.249 |
| 5 | 66,736.4 | 0.232 |
| 6 | 60,917.9 | 0.207 |
| 7 | 56,972.0 | 0.209 |
| 8 | 54,186.7 | 0.182 |
| 9 | 51,587.5 | 0.198 |
| 10 | 49,227.5 | 0.183 |

**La tensión real:** el silhouette más alto matemáticamente es K=2 (0.300) — pero K=2 (básicamente "productos grandes/caros" vs. "chicos/baratos") es casi inútil para un sistema de recomendaciones en la práctica.

### 4.2 Por qué se eligió K=4 (el razonamiento completo)

Se calculó la reducción porcentual de inercia entre pasos consecutivos:

| De K a K | Reducción de inercia |
|---|---|
| 2→3 | 16.3% |
| 3→4 | 17.7% |
| 4→5 | 10.3% |
| 5→6 | 8.7% |
| 6→7 | 6.5% |
| 7→8 | 4.9% |

El salto grande (16-18%) se sostiene hasta 3→4, y después cae a la mitad — el "codo" real está ahí, aunque no se vea como un quiebre visualmente dramático en el gráfico. **K=4** resultó ser el punto de mejor balance: el codo de inercia se estabiliza justo ahí, y el silhouette (0.249) todavía se mantiene bastante por encima de los valores de K≥6 (que ya bajaron a 0.18-0.21). Ni K=2 (matemáticamente "mejor" pero sin utilidad de negocio) ni K≥8 (silhouette ya aplanado, más granularidad sin más cohesión) eran la elección correcta.

**Nota sobre el silhouette general (0.2-0.3 en todo el rango):** según convención está en zona de estructura "débil a moderada" — no hay clusters naturalmente separados con fronteras nítidas, lo cual es esperable porque las features de producto son continuas (no hay categorías con bordes claros en precio o peso).

---

## 5. Resultado final: K-Means con K=4

### 5.1 Tamaño de los clusters (verificación de balance)

| Cluster | Cantidad de productos | % del total |
|---|---|---|
| 0 | 11,068 | 34.2% |
| 1 | 4,354 | 13.5% |
| 2 | 3,751 | 11.6% |
| 3 | 13,150 | 40.7% |

Sin cluster minúsculo aislado (el más chico es 11.6%) — buena señal de que K=4 no dejó ningún grupo funcionando como "cajón de outliers".

### 5.2 Interpretación de cada cluster (usando categoría solo para nombrar, no como input del modelo)

| Cluster | Nombre | Precio prom. | Peso prom. | Veces vendido | Categoría dominante |
|---|---|---|---|---|---|
| 0 | Chicos y económicos | R$47.3 | 345g | 1.7 | health_beauty |
| 1 | Grandes y premium | R$390.9 | 10,015g | 2.3 | furniture_decor |
| 2 | Alta rotación | R$89.1 | 1,173g | **16.2** | bed_bath_table |
| 3 | Precio medio, bajo movimiento | R$163.7 | 1,657g | 1.6 | bed_bath_table |

**Hallazgo interesante:** los clusters 2 y 3 comparten la misma categoría dominante (`bed_bath_table`) pero tienen perfiles de popularidad casi opuestos. Como la categoría nunca entró como input numérico al modelo (solo se usó después para interpretar), que el clustering haya separado productos de la misma categoría en grupos de comportamiento distinto muestra que las features numéricas capturan algo real más allá de "qué tipo de producto es" en el catálogo.

### 5.3 Aclaración importante sobre "alta rotación" (para no malinterpretar el resultado)

`veces_vendido` cuenta **ventas totales** del producto, no compras repetidas del mismo cliente — y ya se estableció que el 97% de los clientes de Olist compra una sola vez. Entonces "alta rotación" en el cluster 2 no significa que existan clientes fieles a ese producto — significa que **muchos clientes distintos, cada uno comprando una sola vez, eligieron ese producto**. Es popularidad amplia, no lealtad repetida.

---

## 6. Limitaciones honestas

**Sobre el caso de uso de recomendaciones:** el ejemplo del challenge es "compra una cafetera, ¿le sugerís café o una motosierra?" — eso requiere capturar **afinidad funcional** entre productos (qué se compra junto, o qué es funcionalmente complementario). Lo que se construyó acá agrupa por **segmento de mercado** (tamaño, precio, popularidad), que es un problema distinto. Sirve para decisiones de negocio como estrategia de precios o gestión de inventario por segmento, pero no resuelve directamente "si compraste X, te recomiendo Y" sin una capa adicional de análisis (por ejemplo, co-ocurrencia de productos dentro de un mismo pedido), que no se implementó en esta misión.

**Otras limitaciones menores:**
- La visualización 2D representa 72.8% de la varianza real, no el 100%.
- El silhouette general (0.2-0.3) indica estructura moderada, no clusters con fronteras nítidas.
- No se probaron otros algoritmos de clustering (DBSCAN, jerárquico) que podrían manejar mejor formas de cluster no esféricas.

---

## 7. Para memorizar y entender profundo

### 7.1 Por qué K-Means necesita escalado (y los árboles de Misión 1 no)

K-Means asigna cada punto al centroide más cercano midiendo **distancia euclidiana** — literalmente la raíz de la suma de diferencias al cuadrado en cada dimensión. Si las dimensiones tienen escalas muy distintas, la de mayor magnitud numérica domina el cálculo de distancia sin importar su relevancia real. Los árboles de decisión (Misión 1), en cambio, dividen el espacio por umbrales independientes en cada dimensión ("si precio > 100"), sin nunca calcular una distancia combinada entre variables — por eso son inmunes al problema de escala.

**Pregunta que te pueden hacer:** *"¿Por qué aplicaste log ANTES del StandardScaler y no al revés, o solo uno de los dos?"* — porque resuelven problemas distintos: el log corrige la **forma** de la distribución (asimetría, cola larga), el StandardScaler corrige la **escala** (centrar en 0, desvío 1). Aplicar solo StandardScaler sobre una distribución muy asimétrica mantiene la asimetría, solo que centrada — el problema de fondo persiste.

### 7.2 Qué es PCA, en términos simples pero precisos

PCA busca las direcciones (combinaciones lineales de las features originales) donde los datos tienen **mayor varianza** — es decir, donde más "se dispersan" los puntos. La primera componente es la dirección de mayor varianza posible; la segunda es la siguiente dirección de mayor varianza que sea **perpendicular** (no correlacionada) a la primera; y así sucesivamente. El resultado es un nuevo sistema de coordenadas donde las primeras componentes concentran la mayor parte de la información, permitiendo reducir dimensiones con la menor pérdida posible.

**Por qué las componentes "significan algo" en este caso (tamaño y popularidad):** las componentes de PCA no vienen con nombre — hay que interpretarlas mirando qué features originales contribuyen más a cada una, o (como se hizo acá) observando qué patrón se ve al graficar los datos coloreados por cluster y comparando contra la tabla de promedios reales por cluster.

**Pregunta que te pueden hacer:** *"¿Por qué el componente 1 explica tanto (52.7%) él solo?"* — porque precio, peso y volumen están naturalmente correlacionados en un catálogo real (productos grandes tienden a ser más caros y pesados), así que gran parte de la varianza del dataset se puede explicar moviéndose a lo largo de un único eje combinado de "magnitud", en vez de necesitar ejes separados para cada una de esas tres variables.

### 7.3 Elbow method vs. silhouette score — cuándo confiar en cuál

- **Inercia (elbow):** suma de las distancias al cuadrado entre cada punto y el centroide de su cluster. Siempre baja al aumentar K (más clusters = cada punto tiene un centroide más cercano), así que nunca hay un mínimo real — se busca el punto donde la curva de mejora se aplana ("el codo").
- **Silhouette:** para cada punto, compara qué tan cerca está de los puntos de su propio cluster contra qué tan cerca está del cluster más próximo distinto al suyo. Va de -1 a 1; valores más altos indican clusters mejor separados y cohesivos.

**Por qué pueden estar en tensión (como pasó acá):** la inercia siempre "prefiere" más clusters (matemáticamente inevitable), mientras que el silhouette puede preferir menos clusters si eso da fronteras más limpias. El silhouette más alto no siempre es la mejor elección práctica — hay que combinarlo con criterio de negocio (K=2 daba el silhouette más alto pero era inútil para el objetivo real).

### 7.4 Qué es `log1p` y por qué no simplemente `log`

`log1p(x) = log(x + 1)`. La razón técnica de sumar 1 antes del logaritmo es que `log(0)` es matemáticamente indefinido (tiende a menos infinito) — y varias de las features de este dataset pueden tener valores en 0 (por ejemplo, `flete_promedio` en algunos casos). `log1p` evita ese error manteniendo la propiedad de comprimir la cola larga de valores grandes sin distorsionar los valores pequeños cercanos a 0.

**Pregunta que te pueden hacer:** *"¿Por qué no se aplicó log a `veces_vendido` de forma distinta, ya que sigue asimétrico después?"* — porque la asimetría remanente en `veces_vendido_log` no es un error de transformación, es un patrón real del catálogo (la gran mayoría de productos efectivamente se vendió una sola vez) — forzar más transformación ahí distorsionaría información genuina en vez de corregir un artefacto de escala.

### 7.5 Por qué esta misión no tiene "R²" ni "F1" — el cambio de paradigma de evaluación

Misiones 1 y 2 son **aprendizaje supervisado**: existe una respuesta correcta conocida (el tiempo de entrega real, la calificación real) contra la cual comparar la predicción del modelo. Misión 3 es **aprendizaje no supervisado**: no hay una "respuesta correcta" de qué cluster debería tener cada producto — el algoritmo descubre estructura en los datos sin que se le diga de antemano cuál es la agrupación correcta. Por eso las métricas de evaluación son distintas: en vez de comparar contra una verdad conocida, se mide **cohesión interna** (silhouette, inercia) y se valida la utilidad del resultado con **interpretación de negocio** (¿tienen sentido los perfiles de cada cluster?), no con una métrica numérica única.

**Pregunta que te pueden hacer:** *"¿Cómo sabés que los clusters son 'buenos' si no hay una respuesta correcta contra la cual comparar?"* — la validación es combinada: matemática (silhouette score, balance de tamaños entre clusters, verificación de que no hay outliers aislados dominando un cluster) e interpretativa (los perfiles resultantes tienen coherencia de negocio explicable, como "productos grandes y premium" vs. "productos chicos y económicos", en vez de ser agrupaciones arbitrarias sin lectura posible).
