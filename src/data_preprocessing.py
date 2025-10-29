"""Data preprocessing utilities for image captioning."""

import re
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import nltk
from nltk.corpus import stopwords

from config import (
    CAPTIONS_FILE, START_TOKEN, END_TOKEN, PAD_TOKEN, 
    UNK_TOKEN, MAX_CAPTION_LENGTH, VOCAB_SIZE, TOKENIZER_FILE
)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class CaptionPreprocessor:
    """Preprocess captions for training."""
    
    def __init__(self, vocab_size=VOCAB_SIZE, max_length=MAX_CAPTION_LENGTH):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.tokenizer = None
        
    def load_captions(self, captions_file=CAPTIONS_FILE):
        """Load captions from file."""
        captions_dict = {}
        
        with open(captions_file, 'r') as f:
            next(f)  # Skip header
            for line in f:
                parts = line.strip().split(',', 1)
                if len(parts) == 2:
                    image_id, caption = parts
                    # Remove .jpg extension and caption number
                    image_name = image_id.split('.')[0]
                    
                    if image_name not in captions_dict:
                        captions_dict[image_name] = []
                    captions_dict[image_name].append(caption)
        
        return captions_dict
    
    def clean_caption(self, caption):
        """Clean and normalize caption text."""
        # Convert to lowercase
        caption = caption.lower()
        
        # Remove special characters and digits
        caption = re.sub(r'[^a-z\s]', '', caption)
        
        # Remove extra whitespace
        caption = ' '.join(caption.split())
        
        # Add start and end tokens
        caption = f"{START_TOKEN} {caption} {END_TOKEN}"
        
        return caption
    
    def clean_captions(self, captions_dict):
        """Clean all captions in the dictionary."""
        cleaned = {}
        for image_id, captions in captions_dict.items():
            cleaned[image_id] = [self.clean_caption(cap) for cap in captions]
        return cleaned
    
    def build_vocabulary(self, captions_dict):
        """Build vocabulary from captions."""
        all_captions = []
        for captions in captions_dict.values():
            all_captions.extend(captions)
        
        # Create and fit tokenizer
        self.tokenizer = Tokenizer(
            num_words=self.vocab_size,
            oov_token=UNK_TOKEN,
            filters='',
            lower=False
        )
        self.tokenizer.fit_on_texts(all_captions)
        
        # Calculate actual vocabulary size
        vocab_size = min(len(self.tokenizer.word_index) + 1, self.vocab_size)
        
        print(f"Vocabulary size: {vocab_size}")
        print(f"Total captions: {len(all_captions)}")
        
        return vocab_size
    
    def calculate_max_length(self, captions_dict):
        """Calculate maximum caption length."""
        max_len = 0
        for captions in captions_dict.values():
            for caption in captions:
                tokens = caption.split()
                max_len = max(max_len, len(tokens))
        
        # Use configured max length or calculated max length
        final_max_length = min(max_len, self.max_length)
        print(f"Maximum caption length: {final_max_length}")
        
        return final_max_length
    
    def captions_to_sequences(self, captions):
        """Convert captions to sequences of token indices."""
        sequences = self.tokenizer.texts_to_sequences(captions)
        return pad_sequences(sequences, maxlen=self.max_length, padding='post')
    
    def save_tokenizer(self, filepath=TOKENIZER_FILE):
        """Save tokenizer to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print(f"Tokenizer saved to {filepath}")
    
    def load_tokenizer(self, filepath=TOKENIZER_FILE):
        """Load tokenizer from disk."""
        with open(filepath, 'rb') as f:
            self.tokenizer = pickle.load(f)
        print(f"Tokenizer loaded from {filepath}")
        return self.tokenizer
    
    def sequence_to_text(self, sequence):
        """Convert sequence back to text."""
        words = []
        for idx in sequence:
            if idx == 0:  # Padding
                continue
            word = self.tokenizer.index_word.get(idx, UNK_TOKEN)
            if word == END_TOKEN:
                break
            if word != START_TOKEN:
                words.append(word)
        return ' '.join(words)


def create_data_splits(captions_dict, train_split=0.7, val_split=0.15):
    """Split data into train, validation, and test sets."""
    image_ids = list(captions_dict.keys())
    np.random.shuffle(image_ids)
    
    train_size = int(len(image_ids) * train_split)
    val_size = int(len(image_ids) * val_split)
    
    train_ids = image_ids[:train_size]
    val_ids = image_ids[train_size:train_size + val_size]
    test_ids = image_ids[train_size + val_size:]
    
    print(f"Data splits - Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")
    
    return train_ids, val_ids, test_ids


if __name__ == "__main__":
    # Test preprocessing
    preprocessor = CaptionPreprocessor()
    
    print("Loading captions...")
    captions_dict = preprocessor.load_captions()
    
    print("Cleaning captions...")
    cleaned_captions = preprocessor.clean_captions(captions_dict)
    
    print("Building vocabulary...")
    vocab_size = preprocessor.build_vocabulary(cleaned_captions)
    
    print("Calculating max length...")
    max_length = preprocessor.calculate_max_length(cleaned_captions)
    
    print("Saving tokenizer...")
    preprocessor.save_tokenizer()
    
    print("\nSample caption:")
    sample_id = list(cleaned_captions.keys())[0]
    print(f"Image: {sample_id}")
    print(f"Caption: {cleaned_captions[sample_id][0]}")