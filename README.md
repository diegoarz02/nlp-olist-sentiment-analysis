# Inteligencia de Fricción en Olist — Análisis de Sentimientos en E-Commerce

Minería de opiniones y análisis de sentimientos sobre las reseñas reales (en portugués)
del marketplace brasileño **Olist**. El objetivo es pasar de un análisis *descriptivo*
a uno *prescriptivo-preventivo*: identificar **qué causa la insatisfacción del cliente**
y cómo anticiparla.

**Autor:** Diego Araujo

---

## Resumen

A partir de ~100 000 pedidos y sus reseñas, el proyecto reconstruye la "anatomía de la
fricción" del cliente combinando análisis exploratorio, NLP en portugués, inferencia
causal y un motor preventivo. Principales hallazgos:

- El **retraso en la entrega** es el predictor causal más potente de una reseña negativa
  (OR ≈ 2.5–3.5): cada día adicional de retraso degrada la calificación de forma medible.
- La plataforma es **bimodal**: ~56 % de promotores (5★) frente a una masa crítica de
  ~16 % de detractores (1–2★).
- Existen **"combos letales"** (combinaciones vendedor × categoría × logística) que casi
  garantizan una mala experiencia, detectables con reglas de asociación.

## Estructura del análisis

| Fase | Contenido | Técnicas |
|------|-----------|----------|
| **0** | EDA y preparación de datos | Polars (*lazy evaluation*), perfilado de nulos |
| **1** | Salud de marca | NPS, distribución de calificaciones |
| **2** | Geografía de la fricción | Mapa coroplético por estado, `delivery_delta` |
| **3** | Trampas de insatisfacción | Reglas de asociación (Confianza, Lift, métrica de Zhang) |
| **4** | NLP & ABSA en portugués | Normalización, stop-words NLTK, *aspect-based sentiment* |
| **4b** | Validación | Transformers / BERT multilingüe |
| **5** | Inferencia causal | DoWhy (DAG + ATE + pruebas de refutación) |
| **6** | Motor preventivo | Score de riesgo + grafo bipartito vendedor–categoría |
| **7** | Curiosidades del dataset | Patrones horarios, longitud de reseñas, precio vs. rating |

## Stack

`Python` · `Polars` · `pandas` · `scikit-learn` · `NLTK` · `Transformers (BERT)` ·
`DoWhy` · `mlxtend` · `NetworkX` · `Plotly` · `statsmodels` · `WordCloud`

## Datos

El análisis usa el conjunto público **Olist Brazilian E-Commerce Public Dataset**
(reseñas, pedidos, productos y vendedores), disponible en Kaggle:
<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>.

El CSV consolidado utilizado (`data_olist_final_v5.csv`, ~84 MB) **no se incluye** en el
repositorio por su tamaño. El notebook detecta automáticamente cualquier `.csv` en el
directorio raíz, así que basta con colocar el archivo de datos junto al notebook para
reproducir el análisis. El `brazil_states.geojson` necesario para el mapa sí está incluido
(y, si falta, el notebook lo descarga automáticamente).

## Cómo ejecutar

```bash
pip install -r requirements.txt
jupyter lab   # o jupyter notebook
```

Abre `analisis_sentimientos_olist.ipynb` y ejecuta las celdas en orden. El notebook ya
incluye todas las salidas (gráficos y tablas), por lo que también puede leerse directamente
en GitHub sin ejecutarlo.

> Nota: la fase de validación con BERT descarga un modelo de Hugging Face y se beneficia de
> una GPU; es opcional y el resto del análisis funciona sin ella.
