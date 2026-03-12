# 🔍 Phishing Email Detector

Modelo de Machine Learning que detecta correos electrónicos de **phishing** utilizando procesamiento de lenguaje natural (NLP) y clasificación con Naive Bayes.

## ⚙️ Tecnologías

| Librería | Uso |
|---|---|
| **scikit-learn** | TF-IDF vectorización, Multinomial Naive Bayes, métricas |
| **pandas** | Manipulación del dataset |
| **NLTK** | Tokenización, stopwords, lematización |
| **joblib** | Serialización del modelo |

## 📁 Estructura del Proyecto

```
phishing-email-detector/
├── dataset/
│   └── emails.csv              # Dataset de ejemplo (phishing + legítimos)
├── model/
│   ├── train_model.py          # Entrenamiento del modelo
│   ├── predict.py              # Clasificación de emails
│   └── saved/                  # Modelo y vectorizador guardados
│       ├── phishing_model.pkl
│       └── tfidf_vectorizer.pkl
├── preprocessing/
│   └── text_cleaner.py         # Limpieza y normalización de texto
├── requirements.txt
└── README.md
```

## 🚀 Instalación

```bash
# Clonar el repositorio
git clone https://github.com/tu-usuario/phishing-email-detector.git
cd phishing-email-detector

# Instalar dependencias
pip install -r requirements.txt
```

## 📖 Uso

### 1. Entrenar el modelo

```bash
python model/train_model.py
```

**Salida esperada:**

```
🔍 Phishing Email Detector — Entrenamiento

[✓] Dataset cargado — 30 registros
[✓] Texto preprocesado
[✓] Features extraídos — shape: (30, ...)
[✓] Split — Train: 24 | Test: 6
[✓] Modelo entrenado (MultinomialNB)

==================================================
  ACCURACY: XX.XX%
==================================================

Classification Report:
              precision    recall  f1-score   support
    Legítimo       ...
    Phishing       ...

✅ Entrenamiento completado.
```

### 2. Clasificar un email

```bash
# Clasificación directa
python model/predict.py --text "URGENT: Your account has been compromised. Click here to verify."

# Modo interactivo
python model/predict.py --interactive
```

**Salida esperada:**

```
  Resultado:  🚨 PHISHING
  Confianza:  95.23%
```

## 🧠 Funciones Principales

| Función | Archivo | Descripción |
|---|---|---|
| `clean_text()` | `preprocessing/text_cleaner.py` | Limpia y normaliza texto (HTML, URLs, stopwords, lematización) |
| `extract_features()` | `model/train_model.py` | Extrae features TF-IDF (hasta 5 000 features, bigramas) |
| `train_model()` | `model/train_model.py` | Entrena clasificador Multinomial Naive Bayes |
| `classify_email()` | `model/predict.py` | Clasifica un email y devuelve etiqueta + confianza |

## 📊 Pipeline

```
Email crudo
   │
   ▼
┌──────────────────┐
│  Limpieza texto  │  ← text_cleaner.py
│  (HTML, URLs,    │
│   stopwords,     │
│   lematización)  │
└──────────────────┘
   │
   ▼
┌──────────────────┐
│  TF-IDF          │  ← train_model.py / predict.py
│  Vectorización   │
└──────────────────┘
   │
   ▼
┌──────────────────┐
│  MultinomialNB   │  ← Clasificación
│  Predicción      │
└──────────────────┘
   │
   ▼
 ✅ Legítimo  /  🚨 Phishing
```

## ⚠️ Disclaimer

Este proyecto es **exclusivamente educativo**. El dataset incluido es un ejemplo reducido. Para uso en producción se requiere un dataset significativamente mayor y técnicas de validación más robustas.

## 📝 Licencia

MIT License
