"""
text_cleaner.py — Módulo de preprocesamiento de texto para detección de phishing.

Utiliza NLTK para:
  - Convertir a minúsculas
  - Eliminar etiquetas HTML
  - Eliminar URLs y caracteres especiales
  - Tokenizar
  - Eliminar stopwords
  - Lematizar con WordNetLemmatizer
"""

import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ---------------------------------------------------------------------------
# Descargar recursos de NLTK necesarios (solo la primera vez)
# ---------------------------------------------------------------------------
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Instancias reutilizables
_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words('english'))


def clean_text(text: str) -> str:
    """
    Limpia y normaliza un texto de correo electrónico.

    Pasos:
        1. Convierte a minúsculas.
        2. Elimina etiquetas HTML (<...>).
        3. Elimina URLs (http/https/www).
        4. Elimina caracteres no alfanuméricos.
        5. Tokeniza las palabras.
        6. Elimina stopwords del inglés.
        7. Lematiza cada token.

    Args:
        text: Texto crudo del email.

    Returns:
        Cadena limpia y normalizada.
    """
    if not isinstance(text, str):
        return ''

    # 1. Minúsculas
    text = text.lower()

    # 2. Eliminar etiquetas HTML
    text = re.sub(r'<[^>]+>', ' ', text)

    # 3. Eliminar URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # 4. Eliminar caracteres especiales (conservar solo letras y espacios)
    text = re.sub(r'[^a-záéíóúñü\s]', ' ', text)

    # 5. Tokenizar
    tokens = word_tokenize(text)

    # 6-7. Filtrar stopwords y lematizar
    tokens = [
        _lemmatizer.lemmatize(token)
        for token in tokens
        if token not in _stop_words and len(token) > 2
    ]

    return ' '.join(tokens)


def clean_dataframe(df: pd.DataFrame, column: str = 'text') -> pd.DataFrame:
    """
    Aplica clean_text a una columna de un DataFrame.

    Args:
        df:     DataFrame con los correos electrónicos.
        column: Nombre de la columna que contiene el texto.

    Returns:
        DataFrame con una nueva columna 'clean_text'.
    """
    df = df.copy()
    df['clean_text'] = df[column].apply(clean_text)
    return df
