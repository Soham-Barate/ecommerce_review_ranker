import math
import pickle
from collections import defaultdict
from pathlib import Path

class MarkovGibberishDetector:
    """
    detects gibberish using a Markov Chain model based on character-level bigram probabilities.
    """
    def __init__(self, use_log_probs=True):
        self.use_log_probs = use_log_probs
        self.bigram_counts = defaultdict(int)
        self.unigram_counts = defaultdict(int)
        self.log_probs = defaultdict(float)
        self.threshold = -100.0 # Default, needs calibration
        self.accepted_chars = "abcdefghijklmnopqrstuvwxyz "

    def train(self, text_corpus: list):
        """
        Trains the model on a list of valid English strings.
        """
        print("Training Gibberish Detector...")
        for text in text_corpus:
            text = self._normalize(text)
            for i in range(len(text) - 1):
                bigram = text[i:i+2]
                self.bigram_counts[bigram] += 1
                self.unigram_counts[text[i]] += 1

        self._compute_probabilities()
        print("Training complete.")

    def _normalize(self, text):
        return "".join([c for c in text.lower() if c in self.accepted_chars])

    def _compute_probabilities(self):
        """
        Computes log probabilities for bigrams.
        """
        for bigram, count in self.bigram_counts.items():
            prev_char = bigram[0]
            total_unigrams = self.unigram_counts[prev_char]
            
            # Laplace smoothing
            prob = (count + 1) / (total_unigrams + len(self.accepted_chars))
            self.log_probs[bigram] = math.log(prob)
            
    def evaluate(self, text: str):
        """
        Returns the average log probability of the text.
        Lower values indicate less likely sequences (gibberish).
        """
        text = self._normalize(text)
        if len(text) < 2:
            return 0.0

        log_prob_sum = 0
        for i in range(len(text) - 1):
            bigram = text[i:i+2]
            # Use smooth probability if bigram unseen
            if bigram in self.log_probs:
                log_prob_sum += self.log_probs[bigram]
            else:
                # Penalty for unseen bigram
                log_prob_sum += -10.0 

        # Normalize by length to be invariant to review length
        return log_prob_sum / (len(text) - 1)

    def is_gibberish(self, text: str, threshold: float = None) -> bool:
        if threshold is None:
            threshold = self.threshold
        
        score = self.evaluate(text)
        return score < threshold

    def save_model(self, path: Path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)
            
    @staticmethod
    def load_model(path: Path):
        with open(path, 'rb') as f:
            return pickle.load(f)

if __name__ == "__main__":
    # Test
    detector = MarkovGibberishDetector()
    sample_text = ["This is a good product", "I love this amazing item", "The quality is outstanding"]
    detector.train(sample_text)
    
    test_cases = [
        "This is a valid sentence",
        "asdf jkl qoieurop",
        "lzxcv bnmasd"
    ]
    
    for case in test_cases:
        print(f"Text: {case} | Score: {detector.evaluate(case)}")
