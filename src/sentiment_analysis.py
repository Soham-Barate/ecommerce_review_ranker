from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

class SentimentAnalyzer:
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> dict:
        """
        Extracts sentiment polarity, subjectivity, and VADER compound score.
        """
        if not isinstance(text, str) or not text.strip():
            return {
                "sentiment_polarity": 0.0,
                "sentiment_subjectivity": 0.0,
                "sentiment_compound": 0.0,
                "sentiment_pos": 0.0,
                "sentiment_neu": 0.0,
                "sentiment_neg": 0.0
            }

        # TextBlob for Polarity/Subjectivity
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        # VADER for intensity
        vader_scores = self.vader.polarity_scores(text)
        
        return {
            "sentiment_polarity": polarity,
            "sentiment_subjectivity": subjectivity,
            "sentiment_compound": vader_scores['compound'],
            "sentiment_pos": vader_scores['pos'],
            "sentiment_neu": vader_scores['neu'],
            "sentiment_neg": vader_scores['neg']
        }
