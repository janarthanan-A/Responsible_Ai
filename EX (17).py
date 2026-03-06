import math
import numpy as np
from collections import Counter
import re
import nltk
from nltk import ngrams
nltk.download ('punkt')

def calculate_perplexity(text, n=2) :
    """Calculates the perplexity of text using a simple n-gram model."""
    text = re.sub (r' [^\w\s] ', '', text.lower () ) 
    tokens = nltk.word_tokenize (text)
    if not tokens: return 0.0

    n_grams = list (ngrams (tokens, n) )
    freq_dist = nltk. FreqDist (n_grams)

    N = len (n_grams)
    entropy = -sum (freg dist [ng] * math.log2 (freq dist [ng]/N) for ng in freq dist) 