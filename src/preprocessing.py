import re
import nltk
import nltk
from textblob import TextBlob
from src.gibberish_detector import MarkovGibberishDetector
from langdetect import detect, LangDetectException
from better_profanity import profanity
import pandas as pd

# Download necessary NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('punkt')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

class TextPreprocessor:
    def __init__(self, gibberish_model=None):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.gibberish_detector = gibberish_model
        
        # Load spaCy for more robust processing if needed, keeping it light for now
        # self.nlp = spacy.load("en_core_web_sm")
        
        try:
            profanity.load_censor_words()
        except:
            pass # Fallback if already loaded

    def clean_text(self, text: str) -> str:
        """
        Standard NLP cleaning pipeline.
        """
        if not isinstance(text, str):
            return ""

        # 1. Lowercase
        text = text.lower()
        
        # 2. Remove HTML
        text = re.sub(r'<.*?>', '', text)
        
        # 3. Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # 4. Remove special characters and numbers (keep punctuation relevant to sentiment?)
        # For now, remove most special chars but keep basic punctuation for sentence splitting if needed
        # But for 'clean_text' meant for feature eng, we often strip strictly.
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # 5. Tokenize & Remove Stopwords & Lemmatize
        tokens = text.split()
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens if word not in self.stop_words]
        
        return " ".join(tokens)

    def preprocess_review(self, text: str):
        """
        Full preprocessing pipeline including flags.
        Returns dict with cleaned text and metadata.
        """
        if not isinstance(text, str) or len(text.strip()) == 0:
            return {"text": "", "is_english": False, "is_gibberish": False, "has_profanity": False}
            
        # 1. Language Detection
        try:
            lang = detect(text)
            is_english = lang == 'en'
        except LangDetectException:
            is_english = False

        if not is_english:
             return {"text": text, "is_english": False, "is_gibberish": False, "has_profanity": False}

        # 2. Gibberish Detection
        is_gibberish = False
        if self.gibberish_detector:
            is_gibberish = self.gibberish_detector.is_gibberish(text)
            
        # 3. Profanity Detection
        has_profanity = profanity.contains_profanity(text)
        
        # 4. Spelling Correction (Optional - expensive operation)
        # We can use TextBlob for simple correction
        # corrected_text = str(TextBlob(text).correct()) 
        # Skip for performance on large datasets unless necessary
        
        # 5. Clean
        cleaned_text = self.clean_text(text)
        
        return {
            "cleaned_text": cleaned_text,
            "is_english": is_english,
            "is_gibberish": is_gibberish,
            "has_profanity": has_profanity
        }
