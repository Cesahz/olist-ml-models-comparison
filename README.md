# Olist E-Commerce - Entregas, Sentimiento y Recomendaciones

Proyecto de Machine Learning end-to-end sobre el
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(Kaggle), que explora tres problemas de negocio distintos sobre una plataforma real de
e-commerce brasileña: logística, experiencia de cliente y personalización de catálogo.

El objetivo es recorrer el ciclo completo de un proyecto de ML aplicado: desde la limpieza y el
feature engineering riguroso hasta la comparación de múltiples modelos, la detección de sobreajuste
(overfitting) y la traducción de los hallazgos técnicos en conclusiones accionables para el negocio.

---

## Preguntas que explora el proyecto

1. **Tiempos de entrega** (regresión supervisada) — ¿Se puede predecir con exactitud cuánto va a tardar un pedido en llegar a partir de datos disponibles al momento de la compra? Comparación entre Árbol de Decisión, Random Forest y Gradient Boosting.
2. **Sentimiento en reviews** (NLP / clasificación de texto) — ¿Se puede inferir si una reseña es positiva o negativa a partir del texto en portugués, usando `review_score` como proxy ante la ausencia de una etiqueta explícita? TF-IDF + Naive Bayes (`ComplementNB`) vs. Support Vector Machine (`LinearSVC`).
3. **Recomendaciones y segmentación** (aprendizaje no supervisado) — ¿Existen grupos naturales de productos que permitan pensar en recomendaciones o segmentación estratégica de catálogo? `log1p` + `StandardScaler` + K-Means ($K=4$) y reducción de dimensionalidad con PCA para interpretación y visualización.

---

## Enfoque técnico

- Pipelines reproducibles de `scikit-learn` para preprocesamiento y modelado.
- Comparación sistemática de múltiples modelos por misión con reporte de métricas en train y test.
- Diagnóstico honesto de over/underfitting mediante curvas de validación e identificación de techos teóricos en los datos.
- Preprocesamiento específico para texto en portugués (`RSLPStemmer`, rescate explícito de negaciones).
- Transformaciones robustas para datos asimétricos en clustering (`log1p` antes de estandarizar).
- Conexión transversal entre las tres misiones para formar una historia integral de negocio.

---

## Estructura del proyecto

```
.
├── data/
│   ├── raw/          # CSVs originales de Olist (no versionados)
│   ├── processed/    # Datasets intermedios limpios (no versionados)
│   └── recursos/     # Documentación técnica y guías de estudio por misión
├── notebooks/        # Notebooks reproducibles con outputs ejecutados
│   ├── 00_overview.ipynb
│   ├── 01_entregas.ipynb
│   ├── 02_sentimiento.ipynb
│   └── 03_recomendaciones.ipynb
├── outputs/          # Gráficos y figuras exportadas (no versionados)
├── requirements.txt  # Dependencias del proyecto
└── README.md
```

> **Nota sobre los datos:** Los archivos dentro de `data/raw/` y `outputs/` no se versionan en Git (ver `.gitignore`); el dataset se descarga directamente desde Kaggle y se ubica en `data/raw/`.

---

## Resultados y Comparación de Modelos Ganadores

Cada problema se evaluó contra métricas alineadas con su naturaleza matemática y su impacto en el negocio:

| Misión | Tipo de Aprendizaje | Modelo Ganador | Métrica Principal (Test) | Métrica Secundaria (Test) | Diagnóstico Metodológico |
|---|---|---|---|---|---|
| **1. Entregas** | Supervisado (Regresión) | **Gradient Boosting Regressor** | **MAE = 4.85 días** (train: 4.68) | **$R^2$ = 0.302** (RMSE: 7.17 días) | Sin sobreajuste severo. Techo impuesto por la falta de variables de transporte (el 82% de la varianza ocurre en tránsito). |
| **2. Sentimiento** | Supervisado (NLP / Clasificación) | **SVM (`LinearSVC`)** | **F1-Score macro = 0.90** (train: 0.93) | **Accuracy = 0.92** (Recall negativo: 0.92) | Excelente generalización. Prioriza el recall en reseñas negativas para minimizar clientes insatisfechos desatendidos. |
| **3. Catálogo** | No Supervisado (Clustering) | **K-Means ($K=4$) + PCA** | **Silhouette Score = 0.249** | **Inercia = 74,434.5** (PCA 2D: 72.8% varianza) | Clusters balanceados (11.6% a 40.7%) sin outliers aislados; perfiles comerciales claramente diferenciados. |

---

## La Historia de Negocio: Conexión entre las Tres Misiones

En lugar de tres ejercicios técnicos aislados, los hallazgos componen una narrativa completa sobre las operaciones y la experiencia de usuario en Olist:

```
┌─────────────────────────────────────────┐
│         Misión 1: Logística             │
│  El 82% del tiempo depende de correos.  │
│  Olist usa un SLA inflado (margen).     │
└────────────────────┬────────────────────┘
                     │ Condiciona la satisfacción
                     ▼
┌─────────────────────────────────────────┐
│         Misión 2: Sentimiento           │
│  Las quejas no son por el producto,     │
│  sino por demoras: "não recebi", atraso.│
└────────────────────┬────────────────────┘
                     │ Revela falta de recurrencia (97% compran 1 vez)
                     ▼
┌─────────────────────────────────────────┐
│         Misión 3: Catálogo              │
│  Segmentar productos, no clientes:      │
│  Identificar productos ancla de alta    │
│  rotación vs. artículos de gran flete.  │
└─────────────────────────────────────────┘
```

1. **De la Logística a la Reputación (Misión 1 $\to$ Misión 2):**
   - En la Misión 1 se demostró que el tiempo total de entrega tiene un límite explicativo bajo ($R^2 \approx 0.30$) porque el 82% de la varianza recae en el tramo del transportista, un factor ciego en el dataset.
   - En la Misión 2, el análisis de texto y las nubes de palabras de las reseñas revelaron que la insatisfacción no surge de defectos de fabricación o mala calidad, sino de la experiencia logística: los términos que dominan las reseñas negativas son *"não recebi"*, *"atraso"*, *"cancelado"* y *"esperando"*, mientras que las positivas destacan *"antes do prazo"* y *"entrega rápida"*. **La logística es el motor principal de la reputación de Olist.**

2. **Del Cliente al Catálogo de Productos (Misión 2 $\to$ Misión 3):**
   - Al intentar plantear modelos de retención o segmentación de clientes habituales (como RFM o Churn), los datos revelaron un hecho estructural: el **97% de los compradores de Olist adquiere un producto una sola vez**.
   - Ante la ausencia de un historial recurrente por usuario, segmentar clientes carece de varianza informativa. La decisión analítica correcta fue segmentar el **catálogo de productos** (32,323 artículos) mediante variables físicas, económicas y de demanda (`log1p` + K-Means), permitiendo entender la estructura del inventario.

---

## Interpretación de los Clusters de Catálogo (Misión 3)

El algoritmo K-Means con $K=4$ identificó cuatro perfiles comerciales nítidos:

* **Cluster 0 — Chicos y Económicos (34.2% del catálogo):**
  - *Perfil:* Precio promedio de R$47.3, peso de 345 g, flete bajo (R$14.0) y 1.7 ventas promedio. Categoría dominante: `health_beauty`.
  - *Rol:* Productos de compra impulsiva o ticket bajo con logística sencilla.
* **Cluster 1 — Grandes y Premium (13.5% del catálogo):**
  - *Perfil:* Precio promedio de R$390.9, peso de 10.0 kg, volumen amplio y flete elevado (R$50.0). Categoría dominante: `furniture_decor`.
  - *Rol:* Artículos de alto valor y logística pesada; son los más propensos a sufrir demoras y fricciones en el transporte.
* **Cluster 2 — Alta Rotación / Best Sellers (11.6% del catálogo):**
  - *Perfil:* Precio accesible (R$89.1), peso moderado (1.17 kg) y un volumen de ventas promedio de **16.2 ventas por producto** (diez veces más que el resto). Categoría dominante: `bed_bath_table`.
  - *Rol:* Productos tractores de la plataforma; concentran el volumen transaccional de Olist.
* **Cluster 3 — Precio Medio, Bajo Movimiento (40.7% del catálogo):**
  - *Perfil:* Precio promedio de R$163.7, peso de 1.65 kg y rotación baja (1.6 ventas). Categoría dominante: `bed_bath_table`.
  - *Rol:* Long-tail de productos estándar con baja tracción comercial individual, a pesar de compartir categoría con los de alta rotación.

---

## Conclusiones Estratégicas y Recomendaciones para Olist

Para un tomador de decisiones en Olist, este proyecto ofrece lineamientos claros de negocio:

1. **Repensar la Promesa de Entrega (SLA Dinámico vs. Estático):**
   - Actualmente, `estimated_days` funciona como un margen de seguridad excesivamente holgado (Olist entrega antes de la fecha prometida más del 91% de las veces). Si bien esto previene incumplimientos formales, prometer plazos inflados puede desincentivar la compra inicial frente a competidores con envíos rápidos.
   - **Acción:** Integrar el modelo de Gradient Boosting con predicción por percentiles o márgenes ajustados por estado para ofrecer plazos más competitivos en regiones centrales (como São Paulo).
2. **Priorizar Integraciones y Datos de Transportistas:**
   - La prueba de techo teórico ($R^2 = 0.506$ incluso conociendo el tiempo de despacho del vendedor) demuestra que optimizar modelos dentro de Olist tiene rendimientos decrecientes si no se digitaliza la última milla.
   - **Acción:** Invertir en convenios con transportistas para capturar eventos de tracking intermedio, tipo de vehículo y modalidad de envío.
3. **Mesa de Ayuda Proactiva con Clasificación de Reviews:**
   - El modelo `LinearSVC` alcanzó un Recall de **0.92** en reseñas negativas ponderando clases.
   - **Acción:** Desplegar el clasificador en tiempo real para disparar tickets automáticos de retención y soporte post-venta tan pronto como un cliente publica una review negativa con reclamos de entrega, evitando el daño reputacional en redes o plataformas públicas.
4. **Estrategia Comercial por Segmentos de Producto:**
   - **Para el Cluster 2 (Best Sellers):** Garantizar acuerdos de fulfillment o depósito cercano con los vendedores correspondientes para asegurar stock y despacho inmediato.
   - **Para el Cluster 1 (Muebles y Voluminosos):** Establecer alianzas de flete dedicado para mitigar el alto costo de envío (R$50 promedio) y el riesgo de retrasos en la entrega, causante principal del sentimiento negativo.

---

## Trabajo Futuro Documentado

En los notebooks y reportes técnicos se documentaron oportunidades de mejora metodológica para iteraciones posteriores:

- **Misión 1:** Implementar **Target Encoding out-of-fold** sobre el historial de cumplimiento y tiempo de despacho de cada vendedor. Esta variable explica cerca del 16% de la varianza del tiempo de entrega, pero requiere validación cruzada rigurosa para evitar fuga de datos (data leakage).
- **Misión 2:** Evaluar una arquitectura de clasificación en 3 clases (positivo, neutro, negativo) que incorpore formalmente las reseñas intermedias de 3 estrellas, e incorporar n-gramas (bigramas) en el vectorizador TF-IDF para capturar estructuras compuestas del lenguaje.
- **Misión 3:** Complementar la segmentación de catálogo con un modelo de afinidad funcional y reglas de asociación (**Market Basket Analysis** / co-ocurrencia de productos dentro de una misma orden) para habilitar recomendaciones cruzadas del tipo *"quien compró este artículo también agregó..."*.
