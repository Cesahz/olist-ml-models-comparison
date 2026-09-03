# Misión 1: Predicción de Tiempos de Entrega — Documentación Completa

## Resumen ejecutivo

Este notebook predice cuántos días tarda un pedido de Olist en llegar al cliente, usando regresión con tres modelos de la familia de árboles (Decision Tree, Random Forest, Gradient Boosting). El resultado final es un R² de 0.293 (Gradient Boosting) — un número que **no es malo dado el problema**, sino que refleja un límite real y demostrado matemáticamente en la información que expone el dataset. El hallazgo más importante de esta misión no es el modelo ganador, es el diagnóstico de **por qué** el techo es bajo, respaldado con evidencia cuantitativa propia.

---

## 1. El problema: qué se predice y por qué no es trivial

**Target:** `delivery_time` = `order_delivered_customer_date` − `order_purchase_timestamp`, en días. Esta columna no existe en el dataset original, se construye.

**Por qué no es un problema de regresión simple:** el tiempo de entrega depende de tres etapas encadenadas — aprobación de pago, despacho del vendedor, y tránsito del transportista hasta el cliente. Como se descubrió más adelante (sección 6), el dataset solo expone información parcial de la primera y segunda etapa, y **nada** de la tercera, que es la que más pesa.

---

## 2. Pipeline de datos: decisión por decisión

### 2.1 Filtrado inicial y target

- Se filtró `order_status == 'delivered'` — pedidos cancelados o en tránsito no tienen fecha real de entrega.
- Se descartaron filas con `order_delivered_customer_date` nulo (2.98% del total, ya visible en el overview).
- Resultado: 99,441 → 96,470 filas.

### 2.2 Corte de outliers en el target

No se aplicó una regla genérica (como el IQR clásico, que hubiera cortado en ~29 días). En su lugar se midieron los umbrales reales:

| Umbral | Filas afectadas |
|---|---|
| >30 días | 4,117 (~4.3%) |
| >60 días | 288 (~0.3%) |
| >90 días | 76 |
| >120 días | 43 |

El salto grande está entre 30 y 60 días — ahí la cola deja de ser "entrega lenta pero real" (Brasil es enorme, hay zonas rurales) y empieza a ser caso atípico genuino. Se afinó el rango entre 60-90 y se decidió el corte en **70 días**. También se descartaron las 13 filas con `delivery_time == 0` (errores de registro, no entregas instantáneas reales).

**Resultado:** 96,470 → 96,294 filas.

**Por qué esto importa para defenderlo:** un corte de outliers mal justificado (por ejemplo, aplicar IQR sin pensar el contexto) hubiera descartado casi un percentil entero de entregas legítimas a zonas alejadas. La regla no fue "cuánto es outlier según estadística", fue "dónde el patrón deja de ser comportamiento real y empieza a ser error".

### 2.3 Granularidad: el problema de agregar `order_items`

`orders` tiene una fila por pedido, pero `order_items` tiene más filas que pedidos (112,650 vs 96,470) porque un pedido puede tener varios ítems. Antes de mergear a ciegas, se midió:

- Pedidos con más de 1 ítem: 9,803 de 98,666 (~9.9%) — no es marginal.
- Pedidos con más de 1 vendedor: 1,278 (~1.3%) — chico pero no descartable.

**Reglas de agregación por pedido:**
- `price` → suma (valor total)
- `freight_value` → suma (flete total)
- `product_weight_g` → suma (peso total del envío)
- Volumen → se calculó por ítem (`largo × alto × ancho`) y **luego** se sumó — sumar dimensiones directamente no tiene sentido físico.
- `n_items` → conteo, se volvió feature en sí misma.

### 2.4 Geolocalización: de código postal a distancia real

**Por qué se necesitaba:** `seller_state`/`customer_state` son categorías gruesas (un estado como São Paulo puede tener 500km de diferencia interna). Se buscó una distancia continua real.

**Qué es la tabla `geolocation`:** no es una fila por cliente ni por pedido — es un lookup geográfico independiente que traduce prefijos de código postal a coordenadas lat/lng, con múltiples puntos por prefijo (1,000,163 filas para ~19,015 prefijos únicos).

**Pipeline de distancia:**
1. Agregar `geolocation` por `zip_code_prefix` (promedio de lat/lng) → colapsa a 19,015 filas.
2. Mergear esa versión agregada contra `customers` y `sellers` por separado (dos tablas: `customers_geo`, `sellers_geo`).
3. Mergear a nivel de ítem (no de pedido) para tener lat/lng de comprador y vendedor en la misma fila.
4. Calcular **distancia Haversine** (ver sección de fórmulas más abajo) entre ambos puntos.
5. **Multi-vendedor:** se tomó la **distancia máxima** por pedido — criterio de negocio: el pedido se considera completo recién cuando llega la parte más lejana, no la más cercana.

**Bug de geocodificación encontrado:** el primer cálculo de Haversine dio una distancia máxima de 8,677 km — más del doble de la longitud de Brasil (~4,300 km). Se verificaron los límites de lat/lng de `geo_agregado` y se encontraron 11 prefijos con coordenadas fuera de los límites geográficos de Brasil (lat entre -34/+5, lng entre -74/-34) — errores de geocodificación del dataset original, no de la fórmula. Afectaban a 8 ítems, que se descartaron. Con eso, el máximo bajó a 3,927 km, dentro de rango físico real.

### 2.5 Features temporales y `estimated_days` (agregadas tras revisión externa)

Un research posterior (ver sección 6) señaló que faltaban variables de tiempo. Se agregaron:
- `dia_semana`, `es_fin_semana` — derivadas de `order_purchase_timestamp`.
- `estimated_days` = `order_estimated_delivery_date` − `order_purchase_timestamp`. **No es leakage:** esta fecha se calcula al momento de la compra, antes del despacho — es información legítimamente disponible al momento de predecir, aunque provenga de un sistema interno de Olist con datos que nosotros no tenemos.
- `mes` (mes de compra) — **se agregó y luego se eliminó**, ver sección 5 (bug de leakage).

### 2.6 Región vs. estado — una hipótesis propia que quedó refutada por el dato

Se planteó usar **macro-región** (5 categorías: norte, nordeste, centro_oeste, sudeste, sur) en vez de los 27 estados completos de Brasil, para reducir dimensionalidad y evitar fragmentación en los splits de los árboles.

**Esta hipótesis fue evaluada empíricamente y refutada:** con el volumen real de datos (~96k filas), usar los 27 estados completos (one-hot) dio mejor R² y mejor MAE que usar macro-región. El argumento de "menos dimensionalidad es más seguro" sonaba razonable pero no se sostuvo con el dato real. **Se corrigió**, usando estado completo en la versión final.

### 2.7 Limpieza final de nulos y ceros

- 483 filas con `distance_km` nulo (8 pedidos ausentes por completo de `distancia_por_pedido` + 475 con coordenadas faltantes) → descartadas (0.5%).
- 22 filas con `peso_total_g` o `volumen_total_cm3` en cero (peso físicamente imposible, error de carga de `products`) → descartadas.
- **Dataset final: 95,789 filas.**

### 2.8 Split train/test: por qué 90/10 y no 80/20

La regla 80/20 es un default pensado para datasets chicos, donde el test set necesita masa mínima para ser confiable. Con 95,789 filas, un test de 10% (~9,579 filas) ya es sobrado para métricas estables — y ese volumen extra en train ayuda más, sobre todo a Gradient Boosting (que se beneficia de más datos por ronda de boosting) y a que el cross-validation interno tenga folds más estables. **No se usó estratificación** porque el target es continuo (regresión), no hay clases que preservar.

---

## 3. Los modelos: qué son y por qué se eligieron

### 3.1 Decision Tree Regressor (baseline)

Divide el espacio de features en regiones mediante preguntas binarias ("¿`distance_km` > 500?"), y en cada región final (hoja) predice el promedio de `delivery_time` de los datos de entrenamiento que cayeron ahí.

**Por qué es solo baseline:** sin restricciones, un árbol puede memorizar el training set creando una hoja por cada combinación única de datos — overfitting extremo. Por eso se limita `max_depth` y `min_samples_leaf`.

**Hiperparámetros encontrados por validación (no adivinados):** se barrió `max_depth` de 2 a 80 midiendo R² en train y test. El train sube sin parar (más profundidad = más memorización), pero el test **sube hasta profundidad ~7-8 y después cae** — ese es el punto exacto donde el árbol deja de generalizar y empieza a memorizar ruido. `max_depth=7` fue el óptimo real (R² test = 0.2149). Un segundo barrido de `min_samples_leaf` (con `max_depth=7` fijo) mostró mejora marginal (tercera cifra decimal) al subir de 5 a 100 — se usó `min_samples_leaf=50` como punto de balance.

### 3.2 Random Forest Regressor

Entrena muchos árboles (200 en este caso) con dos fuentes de aleatoriedad:
1. **Bootstrap:** cada árbol ve una muestra aleatoria del training set, con reemplazo.
2. **Selección aleatoria de features en cada split:** evita que todos los árboles dependan de la misma feature dominante.

La predicción final es el **promedio** de todos los árboles. Esto no agrega información nueva (las features siguen siendo las mismas), pero reduce varianza — los errores individuales aleatorios de cada árbol tienden a cancelarse en el promedio.

### 3.3 Gradient Boosting Regressor

A diferencia de Random Forest (árboles independientes en paralelo), Gradient Boosting entrena árboles **secuencialmente**, donde cada árbol nuevo intenta corregir los errores (residuos) del árbol anterior. Es más lento de entrenar pero típicamente más preciso, porque optimiza de forma dirigida en vez de promediar intentos independientes. Fue el modelo ganador final.

**Configuración final:** `n_estimators=200, max_depth=5, learning_rate=0.1`.

---

## 4. Resultados y su interpretación honesta

### 4.1 Evolución de resultados

| Etapa | Modelo | R² test | MAE test |
|---|---|---|---|
| Baseline inicial (6 features básicas) | Decision Tree | 0.214 | 5.20 |
| Final (con estimated_days, temporales, estado) | Decision Tree | 0.262 | 5.001 |
| Final | Random Forest | 0.290 | 4.881 |
| Final | **Gradient Boosting (ganador)** | **0.293** | **4.860** |

### 4.2 Diagnóstico de overfitting/underfitting

En el baseline inicial sin restricciones (`max_depth=8` a ciegas), train y test daban R² muy parecidos (0.245 vs 0.214) — **esto no es buena noticia por sí sola**. Cuando train y test rinden igual de mal, no es "no hay overfitting", es **underfitting**: el modelo no tiene suficiente señal en las features para explicar el target, ni siquiera en los datos que ya vio. La curva de validación de `max_depth` confirmó esto: recién después de profundidad 8 empieza el overfitting real (train sigue subiendo, test cae).

En el modelo final (Gradient Boosting), train R²=0.368 vs test R²=0.293 — un gap moderado, esperable, sin señal de memorización severa.

### 4.3 Feature importance

`distance_km` fue la feature más importante (~0.33), seguida de `estimated_days` (~0.28) y `customer_state_SP` (~0.16). El resto de los estados y variables temporales aportaron cantidades marginales.

---

## 5. Bugs encontrados en el camino (y qué enseñan)

1. **Orden de celdas roto:** al restructurar el notebook, la celda que calculaba `estimated_days`/features temporales quedó *antes* de la celda que creaba `orders_filtrado` — hubiera tirado `NameError` corriendo de arriba a abajo. Funcionaba solo porque se venía ejecutando fuera de orden en el kernel. **Lección: "funciona en mi kernel" no es lo mismo que "funciona corriendo limpio desde cero".**
2. **Imports faltantes:** la curva de validación usaba `DecisionTreeRegressor`, `r2_score` y `plt` que se importaban recién en celdas posteriores.
3. **Celdas duplicadas sin efecto:** una celda de "limpieza final" que corría *después* del split no tenía ningún efecto real sobre `X_train`/`X_test` — quedaba como ruido sin funcionalidad.
4. **Feature `mes` sin año — leakage sutil:** `mes` (1 a 12) sin distinguir 2017 de 2018 terminaba codificando parcialmente *qué período calendario* era cada pedido, no estacionalidad real. Como el split es aleatorio, el modelo podía "reconocer" en qué momento del dataset estaba un pedido en vez de aprender un patrón generalizable. Al sacar `mes`, el R² bajaba de 0.336 a 0.278 en la reproducción externa — es decir, ~17% del R² original no era señal real, era memorización del período.

---

## 6. La revisión externa (Claude Code) — el hallazgo más importante de la misión

Se le pidió a otra instancia de Claude (Claude Code, con acceso a ejecutar el notebook) que auditara el pipeline de forma independiente. Esto separó lo que era **error metodológico corregible** de lo que era **límite real del dataset**.

### 6.1 Descomposición del target en sus tres etapas reales

| Etapa | Media (días) | % de la varianza total |
|---|---|---|
| Compra → pago aprobado | 0.43 | 1% |
| Aprobado → vendedor despacha | 2.79 | 16% |
| Transportista → cliente | 9.18 | **82%** |

El 82% de lo que se intenta predecir ocurre en una etapa de la que el dataset **no expone absolutamente nada**: no hay transportista, no hay modalidad de envío, no hay tracking. Solo hay distancia en línea recta.

### 6.2 Techo teórico (la prueba matemática del límite)

Se entrenó un modelo dándole de regalo el handling real del pedido (dato imposible de tener al momento de predecir, porque todavía no pasó). Aun con esa ventaja de trampa, el R² solo llegó a **0.506**. Esto demuestra que el límite no es de modelado — ni haciendo trampa se logra un modelo fuerte con esta información.

### 6.3 Piso de ruido

Dos pedidos del mismo vendedor al mismo estado siguen teniendo varianza de 74.2 días² entre sí — esto fija un R² máximo teórico de ~0.30 con la granularidad geográfica usada (estado). El resultado final (0.293) está prácticamente en ese piso.

### 6.4 `estimated_days` no es un predictor, es un SLA conservador

Olist entrega antes de la fecha estimada el **91.2%** de las veces. Usar `estimated_days` directamente como predicción da un MAE de 12.7 días (peor que nuestro modelo). Recalibrado linealmente, da R²=0.171. Por eso solo aporta 0.024-0.015 al modelo final pese a sonar como la feature más obvia — no predice, es un colchón de seguridad amplio.

### 6.5 El split aleatorio no mide lo que parece medir

Con split temporal (train = semanas anteriores, test = semanas posteriores, que es el escenario realista de "predecir un pedido nuevo"), el R² se desploma a 0.078 — pero el **MAE mejora** a 3.40 días, porque el período de test resultó ser más homogéneo y rápido. Esto confirma que **R² no es comparable entre splits distintos**; MAE es la métrica más honesta para liderar en este contexto.

### 6.6 Dónde sí hay margen real (no implementado, documentado como próximo paso)

El historial de cumplimiento del vendedor (cuánto tarda habitualmente en despachar) explica el 16% de la varianza y es predecible, porque es una característica relativamente estable del vendedor. Con target encoding **out-of-fold** de esa variable, el R² subiría a ~0.386 (split aleatorio) o el MAE bajaría a 3.22 (split temporal). No se implementó por el riesgo de hacerlo mal en el tiempo disponible (ver sección de conceptos para entender por qué el out-of-fold es delicado).

---

## 7. Limitaciones conocidas (declaradas explícitamente, no ocultas)

- El filtro de coordenadas fuera de Brasil matchea por igualdad exacta de floats sobre un set de latitudes — funciona pero es frágil; sería más robusto filtrar directo por `zip_code_prefix`.
- `.dt.days` trunca hacia abajo — el target queda sesgado ~0.465 días por debajo del valor real exacto.
- `es_fin_semana` es redundante con `dia_semana` para un modelo de árboles (el árbol ya puede derivar esa partición solo).
- La media (en vez de mediana) para agregar `geolocation` por prefijo es más sensible a puntos mal geocodificados.
- No se implementó el historial de vendedor con target encoding out-of-fold (mejora conocida, pendiente).

---

## 8. Para memorizar y entender profundo

Esta sección es la que hay que poder explicar sin notas, porque son los conceptos que sostienen cada decisión "senior" del notebook.

### 8.1 Fórmula de Haversine — qué hace y por qué

Calcula la distancia de "gran círculo" entre dos puntos sobre una esfera (no una línea recta plana), a partir de latitud/longitud:

```
a = sin²(Δφ/2) + cos(φ1)·cos(φ2)·sin²(Δλ/2)
c = 2·atan2(√a, √(1-a))
distancia = R · c        (R = radio terrestre ≈ 6371 km)
```

**Por qué no alcanza con restar lat/lng directo:** un grado de longitud representa una distancia física distinta según la latitud (se comprime cerca de los polos, factor `cos(latitud)`). Restar coordenadas sin corregir esto da una distancia geométricamente incorrecta.

**Pregunta que te pueden hacer:** *"¿Por qué hay que convertir a radianes?"* — porque las funciones trigonométricas de numpy (`sin`, `cos`) esperan radianes, no grados; si no se convierte, el resultado es matemáticamente inválido.

### 8.2 Sesgo vs. varianza (bias-variance tradeoff)

- **Alto sesgo (underfitting):** el modelo es demasiado simple o le faltan features informativas — rinde mal en train Y en test por igual.
- **Alta varianza (overfitting):** el modelo memoriza detalles específicos del training set que no generalizan — rinde muy bien en train, mal en test.
- **Cómo se diagnostica:** comparando métricas en train vs. test. Gap chico y ambos malos = sesgo. Gap grande = varianza.
- **Por qué la curva de validación de `max_depth` es la prueba visual de esto:** train sube monótonamente con la profundidad (más capacidad = más memorización posible), test sube y después cae (el punto de caída es donde arranca el overfitting).

**Pregunta que te pueden hacer:** *"¿Cómo supiste que max_depth=7 era el óptimo y no lo adivinaste?"* — porque se midió sistemáticamente el R² de test en un rango completo (2 a 80) y se identificó el máximo real, no se asumió.

### 8.3 Data leakage — por qué es más sutil de lo que parece

Leakage no es solo "usar el target como feature por error". Es **usar cualquier información que en el mundo real no estaría disponible en el momento exacto de predecir**. El caso de `mes` sin año es el ejemplo más importante de esta misión: la variable en sí no es ilegítima (mes de compra es una idea razonable), pero mal construida terminó filtrando *en qué corte temporal del dataset* caía cada fila — información que un split aleatorio no debería dejar "espiar".

**Contraste con `estimated_days`:** esta sí es legítima aunque venga de un sistema externo, porque existe objetivamente en el momento de la compra, antes de que el pedido se despache. La pregunta correcta para detectar leakage no es "¿de dónde viene el dato?", es "¿existía este valor en el momento en que tendría que predecir, en la vida real?".

### 8.4 Target encoding out-of-fold — por qué es delicado

Si querés usar "el promedio histórico de handling time de este vendedor" como feature, la forma ingenua (calcular el promedio de TODAS las filas del vendedor, incluyendo la fila actual) mete leakage: la fila que estás prediciendo contribuyó a calcular su propia feature.

**Solución correcta:**
1. Dividir el training set en K folds (ej. 5).
2. Para cada fold, calcular el promedio del vendedor usando **solo los otros folds**.
3. Usar ese promedio como feature para las filas del fold actual.
4. Repetir para cada fold.

Así el "historial" que ve cada fila es genuinamente anterior/externo a ella, no contaminado por su propio valor.

**Pregunta que te pueden hacer:** *"¿Por qué no lo implementaste si sabías que mejoraba el resultado?"* — respuesta honesta: por el riesgo de implementarlo mal bajo presión de tiempo, dado que un error ahí (leakage sutil) sería peor que no tener la feature — se documentó como paso siguiente explícito en vez de arriesgar una implementación apurada.

### 8.5 Por qué escalar no aplica acá pero sí en Misión 3

Los modelos basados en árboles (Decision Tree, Random Forest, Gradient Boosting) dividen el espacio por umbrales ("si `distance_km` > 500"), no por distancias euclidianas entre puntos — son insensibles a la escala de las variables. Por eso en esta misión no hizo falta `StandardScaler`. Esto cambia por completo en Misión 3 (K-Means, PCA), que sí miden distancia real entre puntos.

### 8.6 R², MAE y RMSE — qué mide cada uno y cuándo usar cuál

- **MAE (Mean Absolute Error):** error promedio en las unidades originales (días). Fácil de comunicar ("nos equivocamos en promedio X días"). No se ve afectado desproporcionadamente por outliers.
- **RMSE (Root Mean Squared Error):** penaliza más los errores grandes (los eleva al cuadrado antes de promediar). Si RMSE >> MAE, indica que hay una cola de errores grandes tirando el número hacia arriba.
- **R² (coeficiente de determinación):** proporción de la varianza del target que el modelo logra explicar, comparado contra el baseline trivial de "predecir siempre el promedio". Es sensible a la varianza del propio conjunto de test — por eso puede variar mucho entre un split aleatorio y uno temporal, incluso si el modelo es el mismo.

**Pregunta que te pueden hacer:** *"Con split temporal el R² cayó a 0.078 pero decís que mejoró. ¿Cómo?"* — porque el MAE bajó a 3.40 (mejora real en error absoluto), pero el R² depende también de cuánta varianza tenía el test set en sí — un período más homogéneo tiene menos varianza total, así que aunque el modelo prediga mejor en términos absolutos, el R² (que es relativo a esa varianza) puede verse peor. Por eso se recomienda liderar con MAE, no con R², cuando se comparan splits distintos.
