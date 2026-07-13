"""
utils.py
--------
Shared text-cleaning function.
Both train_model.py and app.py import this, so the SAME cleaning
steps are applied during training and during live prediction.
(If these two didn't match, the model would perform badly in the app
 even though it looked fine during training — a very common real bug.)
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK data only if it isn't already present (keeps startup fast after first run)
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords', quiet=True)

stemmer = PorterStemmer()
STOP_WORDS = set(stopwords.words('english'))


def clean_text(text: str) -> str:
    """
    Cleans a raw message before it goes into the model:
    1. Lowercase everything          -> "FREE" and "free" should mean the same thing
    2. Remove punctuation/numbers     -> keep only letters and spaces
    3. Remove stopwords                -> drop words like "the", "is", "at" (little meaning)
    4. Stem each word                  -> "winning", "wins", "won" all become "win"
    """
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in STOP_WORDS and len(w) > 1]
    return " ".join(words)
