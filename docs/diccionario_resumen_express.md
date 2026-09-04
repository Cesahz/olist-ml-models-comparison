# Diccionario de Bolsillo y Repaso Rápido: Olist Challenge

> **Para leer en el bus:** Este documento resume los conceptos clave de las 3 misiones estructurados como un diccionario de consulta rápida con ejemplos simples, seguido de la narrativa general del proyecto.

---

## Diccionario Rápido de Conceptos (Término por Término)

### Conceptos Generales de Machine Learning
* **Aprendizaje Supervisado:** El modelo aprende con las respuestas correctas al lado (ej: predecir días conociendo los días reales, o predecir quejas conociendo las estrellas). Misiones 1 y 2.
* **Aprendizaje No Supervisado:** Nadie le da respuestas correctas al modelo. El algoritmo busca patrones, similitudes o agrupamientos ocultos por sí solo. Misión 3 (Clustering).
* **Target ($y$):** La variable objetivo que queremos predecir (en Misión 1 son días de entrega; en Misión 2 es 0 o 1).
* **Features ($X$):** Las columnas o pistas numéricas que le damos al modelo para que pueda predecir el Target.
* **Overfitting (Sobreajuste):** Cuando el modelo memoriza los datos de entrenamiento como un loro. Saca 99% en Train, pero reprueba en Test (70%). Se diagnostica comparando Train vs. Test.
* **Baseline:** El modelo más simple de referencia (el punto de partida) contra el cual se mide si los modelos avanzados realmente valen la pena (en Misión 1 fue el árbol de decisión).
* **Data Leakage (Fuga de Datos):** El error metodológico grave de darle al modelo información del futuro o permitir que el conjunto de Test contamine el preprocesamiento de Train.

---

### Misión 1: Predicción Logística (Regresión)
* **MAE (Mean Absolute Error):** Error Absoluto Medio. Mide el desvío directo en **días reales**. Si el MAE es 4.85, el modelo se equivoca en promedio por menos de 5 días.
* **RMSE (Root Mean Squared Error):** Raíz del Error Cuadrático Medio. También mide en días, pero eleva al cuadrado las diferencias antes de promediar, por lo que **castiga con mucha dureza los errores gigantes** (pedidos con retrasos extremos).
* **$R^2$ (Coeficiente de Determinación):** Porcentaje de la variación del problema que el modelo logra explicar (de 0% a 100%). Un $R^2 = 0.30$ significa que explicamos el 30% de la logística con los datos disponibles.
* **Fórmula de Haversine:** Fórmula matemática para calcular la distancia real en línea curva sobre la superficie de la Tierra (círculo máximo) usando latitud y longitud.
* **Gradient Boosting Regressor (Ganador):** Ensamble de 200 árboles en fila secuencial donde cada árbol nuevo se entrena para **corregir los errores y residuos que dejó el árbol anterior**. Ganó por su precisión superior (MAE 4.85 d, $R^2$ 0.302).
* **El Techo del 82%:** Descubrimiento senior: el 82% del tiempo de entrega ocurre durante el viaje del camión postal, etapa sobre la cual Olist no tiene ningún dato de telemetría en el dataset.
* **La Prueba con Trampa:** Experimento deliberado donde se le dio al modelo el dato del futuro (días reales de despacho del vendedor). Aun así el $R^2$ solo llegó a 0.506, demostrando que la barrera predictiva está en la falta de datos del transporte y no en el algoritmo.

---

### Misión 2: Clasificación de Sentimiento (NLP)
* **NLP (Natural Language Processing):** Procesamiento de Lenguaje Natural; rama de la IA que enseña a las computadoras a procesar, entender y clasificar texto humano.
* **Stopwords (Palabras Vacías):** Palabras de relleno gramatical (*"de"*, *"el"*, *"con"*) que no aportan contenido emocional y que las librerías borran automáticamente para ahorrar memoria.
* **Rescate de Negaciones:** Corrección técnica crítica sobre NLTK: evitar que borre `não`, `nunca` y `nem`. Si se borraban, la frase *"não recebi"* se convertía en *"recebi"*, invirtiendo el sentido del 22% de las opiniones.
* **RSLPStemmer:** Tijera gramatical específica para portugués basada en reglas de sufijos. Corta las terminaciones de los verbos para llevarlos a su raíz común (`entregou`, `entrega` $\to$ `entreg`).
* **TF-IDF:** La balanza estadística que convierte palabras en números decimales continuos (entre 0 y 1). Mide qué tan frecuente es una palabra en una reseña puntual (TF) multiplicado por qué tan rara y específica es en el resto del catálogo (IDF).
* **`stratify=y`:** Instrucción que obliga a que tanto el 80% de Train como el 20% de Test tengan exactamente la misma proporción de opiniones positivas (71%) y negativas (29%).
* **`ComplementNB`:** Variante de Naive Bayes que calcula probabilidades mirando el complemento (la clase contraria), ideal para datasets desbalanceados.
* **`LinearSVC` (Ganador):** Máquina de Vectores de Soporte Lineal. Traza un hiperplano (muralla divisoria recta) que maximiza el margen de seguridad entre opiniones felices y quejas en un espacio de 2,463 dimensiones.
* **Recall (Sensibilidad):** De todas las quejas reales que existieron, ¿qué porcentaje logró capturar el modelo? LinearSVC alcanzó un **92% de Recall en quejas**.
* **Precision:** De todas las alarmas de queja que sonaron, ¿cuántas eran quejas reales y cuántas falsas alarmas? LinearSVC logró un **82% de Precision**.
* **F1-Score:** El promedio balanceado entre Precision y Recall (0.90 en test).

---

### Misión 3: Segmentación de Catálogo (Clustering)
* **Clustering:** Agrupamiento automático de observaciones según su parecido físico y comercial, sin etiquetas previas.
* **¿Por qué Productos y no Clientes?:** El 97% de los compradores de Olist adquiere una sola vez en la vida. Sin recurrencia, segmentar clientes carece de varianza; por ello se segmenta el catálogo de 32,323 productos.
* **`np.log1p` ($\ln(x+1)$):** Transformación logarítmica para comprimir la asimetría de cola larga (precios y pesos astronómicos) y evitar que productos millonarios aplasten la escala euclidiana.
* **StandardScaler:** Escala las 5 variables a media 0 y desvío 1 para que kilos, centímetros cúbicos y reales compitan en igualdad de condiciones.
* **PCA (Análisis de Componentes Principales):** Técnica de reducción dimensional. Comprime las 5 variables en 2 componentes principales ortogonales conservando el **72.8% de la varianza total** (PC1: Tamaño y Costo, 52.7%; PC2: Popularidad Comercial, 20.1%).
* **K-Means:** Algoritmo que ubica $K$ centroides en el mapa y agrupa cada producto según el centroide más cercano.
* **Inercia (Método del Codo):** Mide la dispersión interna dentro de cada cluster. Al aumentar $K$ siempre baja; se busca el punto donde la curva se dobla como un codo ($K=4$).
* **Silhouette Score:** Coeficiente (-1 a +1) que mide si los grupos están bien separados entre sí. $K=2$ da la nota máxima (0.30) pero es una solución trivial e inútil (caro vs. barato). Se seleccionó **$K=4$** porque mantiene un Silhouette sano (**0.25**) y genera 4 grupos operativos con sentido de negocio.
* **Best Sellers vs. Long-Tail:** En el Cluster 2 (`bed_bath_table`) están los productos de alta rotación (16.2 ventas promedio, R$ 89), mientras que en el Cluster 3 está la cola larga de baja rotación (1.6 ventas promedio, R$ 164), demostrando que dentro de la misma categoría conviven realidades comerciales opuestas.

---

## Guion Rápido de Presentación (2 minutos)

1. **Introducción:**
   *"Analicé el ecosistema de Olist a través de 3 misiones complementarias que conectan la operación física con la satisfacción del cliente y la estrategia de catálogo."*
2. **Misión 1 (Logística):**
   *"Con Gradient Boosting alcanzamos un error medio de 4.8 días. Descubrí que el 82% de la variabilidad recae en el transporte de Correios, sobre el cual no hay telemetría; demostré mediante una prueba de estrés con datos del futuro que el techo del 30% se debe a la falta de datos del transportista y no al modelo."*
3. **Misión 2 (Sentimiento / NLP):**
   *"Procesé las reseñas en portugués con TF-IDF tras rescatar las partículas de negación para no invertir el sentido del 22% del corpus. Con LinearSVC obtuvimos 92% de exactitud y 92% de captura de quejas. El análisis léxico demostró que la insatisfacción de los clientes proviene de los retrasos logísticos de la Misión 1 y no de los productos."*
4. **Misión 3 (Catálogo / Clustering):**
   *"Como el 97% de los clientes compra una sola vez, descarté segmentar usuarios y segmenté los 32,323 productos del catálogo mediante K-Means (K=4) y PCA (72.8% de varianza explicada). El modelo aisló los Best Sellers que venden 16 veces más que el resto frente a la cola larga, permitiendo definir políticas de stock y acuerdos de flete dedicado."*
