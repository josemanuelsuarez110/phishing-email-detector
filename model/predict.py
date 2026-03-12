"""
predict.py — Clasificación de emails nuevos con el modelo entrenado.

Carga el modelo y vectorizador guardados en model/saved/ y clasifica
un correo electrónico como legítimo o phishing, mostrando la confianza.
"""

import os
import sys
import argparse
import joblib

# Agregar raíz del proyecto al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from preprocessing.text_cleaner import clean_text


# ---------------------------------------------------------------------------
# Rutas a los artefactos guardados
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'saved', 'phishing_model.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'saved', 'tfidf_vectorizer.pkl')

# Etiquetas legibles
LABELS = {0: '[OK] LEGITIMO', 1: '[!!] PHISHING'}


def load_model():
    """Carga el modelo y vectorizador desde disco."""
    if not os.path.exists(MODEL_PATH):
        print('[ERROR] No se encontro el modelo entrenado.')
        print('        Ejecuta primero:  python model/train_model.py')
        sys.exit(1)

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def classify_email(text: str, model=None, vectorizer=None) -> dict:
    """
    Clasifica un email como phishing o legítimo.

    Args:
        text:       Texto crudo del email.
        model:      Modelo entrenado (se carga automáticamente si es None).
        vectorizer: Vectorizador TF-IDF (se carga automáticamente si es None).

    Returns:
        dict con keys: label (str), is_phishing (bool), confidence (float).
    """
    if model is None or vectorizer is None:
        model, vectorizer = load_model()

    # Limpiar y vectorizar
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])

    # Predicción y probabilidad
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence = probabilities[prediction]

    return {
        'label': LABELS[prediction],
        'is_phishing': bool(prediction),
        'confidence': round(float(confidence), 4),
    }


def interactive_mode(model, vectorizer):
    """Modo interactivo: solicita emails por consola."""
    print('\n[*] Modo interactivo -- Escribe el texto del email (o "salir" para terminar):\n')

    while True:
        text = input('Email > ').strip()
        if text.lower() in ('salir', 'exit', 'quit', ''):
            print('[*] Hasta luego!')
            break

        result = classify_email(text, model, vectorizer)
        print(f'\n  Resultado:  {result["label"]}')
        print(f'  Confianza:  {result["confidence"]:.2%}\n')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Phishing Email Detector - Clasificador',
    )
    parser.add_argument(
        '--text', '-t',
        type=str,
        default=None,
        help='Texto del email a clasificar.',
    )
    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Iniciar modo interactivo.',
    )

    args = parser.parse_args()
    model, vectorizer = load_model()

    if args.text:
        result = classify_email(args.text, model, vectorizer)
        print(f'\n  Resultado:  {result["label"]}')
        print(f'  Confianza:  {result["confidence"]:.2%}\n')
    elif args.interactive:
        interactive_mode(model, vectorizer)
    else:
        # Sin argumentos → modo interactivo por defecto
        interactive_mode(model, vectorizer)


if __name__ == '__main__':
    main()
