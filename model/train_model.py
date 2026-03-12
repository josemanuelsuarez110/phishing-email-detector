"""
train_model.py — Entrenamiento del modelo de detección de phishing.

Pipeline:
    1. Cargar dataset CSV (columnas: text, label).
    2. Limpiar texto con text_cleaner.
    3. Extraer features con TF-IDF (hasta 5 000 features, unigramas + bigramas).
    4. Dividir datos en train/test (80/20).
    5. Entrenar clasificador Multinomial Naive Bayes.
    6. Evaluar con accuracy, classification report y confusion matrix.
    7. Guardar modelo y vectorizador en model/saved/.
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Agregar raíz del proyecto al path para importar preprocessing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from preprocessing.text_cleaner import clean_dataframe


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, '..')
DATASET_PATH = os.path.join(PROJECT_DIR, 'dataset', 'emails.csv')
SAVE_DIR = os.path.join(BASE_DIR, 'saved')


def load_dataset(path: str) -> pd.DataFrame:
    """Carga el dataset CSV y valida las columnas requeridas."""
    df = pd.read_csv(path)
    required = {'text', 'label'}
    if not required.issubset(df.columns):
        raise ValueError(f'El CSV debe contener las columnas: {required}')
    print(f'[+] Dataset cargado -- {len(df)} registros')
    return df


def extract_features(texts, vectorizer=None, fit: bool = True):
    """
    Extrae features TF-IDF del texto.

    Args:
        texts:      Serie o lista de textos limpios.
        vectorizer: Vectorizador existente (para predicción).
        fit:        Si True, ajusta el vectorizador; si False, solo transforma.

    Returns:
        (X, vectorizer) — matriz sparse de features y el vectorizador.
    """
    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=1,
        )

    if fit:
        X = vectorizer.fit_transform(texts)
    else:
        X = vectorizer.transform(texts)

    print(f'[+] Features extraidos -- shape: {X.shape}')
    return X, vectorizer


def train_model(X_train, y_train):
    """
    Entrena un clasificador Multinomial Naive Bayes.

    Returns:
        Modelo entrenado.
    """
    model = MultinomialNB(alpha=1.0)
    model.fit(X_train, y_train)
    print('[+] Modelo entrenado (MultinomialNB)')
    return model


def evaluate_model(model, X_test, y_test):
    """Evalúa el modelo e imprime métricas."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print('\n' + '=' * 50)
    print(f'  ACCURACY: {acc:.2%}')
    print('=' * 50)

    print('\nClassification Report:')
    print(classification_report(
        y_test, y_pred,
        target_names=['Legítimo', 'Phishing'],
    ))

    print('Confusion Matrix:')
    print(confusion_matrix(y_test, y_pred))
    print()

    return acc


def save_artifacts(model, vectorizer, save_dir: str):
    """Guarda modelo y vectorizador en disco."""
    os.makedirs(save_dir, exist_ok=True)

    model_path = os.path.join(save_dir, 'phishing_model.pkl')
    vec_path = os.path.join(save_dir, 'tfidf_vectorizer.pkl')

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)

    print(f'[+] Modelo guardado en  -> {model_path}')
    print(f'[+] Vectorizador en     -> {vec_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print('\n[*] Phishing Email Detector - Entrenamiento\n')

    # 1. Cargar datos
    df = load_dataset(DATASET_PATH)

    # 2. Limpiar texto
    df = clean_dataframe(df, column='text')
    print('[+] Texto preprocesado')

    # 3. Extraer features
    X, vectorizer = extract_features(df['clean_text'])
    y = df['label']

    # 4. Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    print(f'[+] Split -- Train: {X_train.shape[0]} | Test: {X_test.shape[0]}')

    # 5. Entrenar
    model = train_model(X_train, y_train)

    # 6. Evaluar
    evaluate_model(model, X_test, y_test)

    # 7. Guardar
    save_artifacts(model, vectorizer, SAVE_DIR)

    print('[OK] Entrenamiento completado.\n')


if __name__ == '__main__':
    main()
