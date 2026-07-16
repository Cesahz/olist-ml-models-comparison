# Olist E-Commerce - Entregas, Sentimiento y Recomendaciones

Proyecto de Machine Learning end-to-end sobre el
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(Kaggle), que explora tres problemas de negocio distintos sobre una plataforma real de
e-commerce brasilena: logistica, experiencia de cliente y personalizacion.

La idea es recorrer el ciclo completo de un proyecto de ML aplicado - desde la limpieza y el
feature engineering hasta la comparacion de multiples modelos, la deteccion de over/underfitting
y la traduccion de resultados tecnicos en conclusiones accionables para el negocio.

## Preguntas que explora el proyecto

1. **Tiempos de entrega** (regresion supervisada) - ¿Se puede predecir cuanto va a tardar un
   pedido en llegar a partir de datos disponibles al momento de la compra? Comparacion entre
   Arbol de Decision, Random Forest y Gradient Boosting.
2. **Sentimiento en reviews** (NLP / clasificacion de texto) - ¿Se puede inferir si una reseña
   es positiva o negativa a partir del texto, usando `review_score` como proxy de sentimiento
   ante la ausencia de una etiqueta explicita? TF-IDF + Naive Bayes / SVM.
3. **Recomendaciones inteligentes** (aprendizaje no supervisado) - ¿Existen grupos naturales de
   clientes o productos que permitan pensar en recomendaciones o segmentacion? K-Means + PCA
   para reduccion de dimensionalidad y visualizacion de clusters.

## Enfoque tecnico

- Pipelines de `scikit-learn` para preprocesamiento y modelado reproducible.
- Comparacion sistematica de multiples modelos por mision (no un unico modelo "ganador" sin
  contraste).
- Deteccion explicita de over/underfitting (curvas de aprendizaje/validacion, comparacion
  train vs. test).
- Visualizaciones orientadas a interpretacion, no solo a metricas.
- Cierre con una comparacion transversal entre las tres misiones y conclusiones estrategicas
  de negocio.

## Estructura del proyecto

```
.
├── data/
│   ├── raw/          # CSVs originales de Olist (no versionados)
│   └── processed/    # datasets limpios/derivados (no versionados)
├── notebooks/        # notebooks de cada mision
├── outputs/          # figuras, modelos y resultados exportados (no versionados)
└── README.md
```

El contenido de `data/` y `outputs/` no se versiona en git (ver `.gitignore`); el dataset se
descarga manualmente desde Kaggle y se ubica en `data/raw/`.


