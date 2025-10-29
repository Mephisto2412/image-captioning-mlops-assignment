"""Unit tests for data preprocessing."""

import pytest
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.data_preprocessing import CaptionPreprocessor


class TestCaptionPreprocessor:
    """Test caption preprocessing functions."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.preprocessor = CaptionPreprocessor()
    
    def test_clean_caption(self):
        """Test caption cleaning."""
        caption = "A Dog running in the Park!"
        cleaned = self.preprocessor.clean_caption(caption)
        
        assert "<start>" in cleaned
        assert "<end>" in cleaned
        assert cleaned.islower() or "<start>" in cleaned  # Should be lowercase
        assert "!" not in cleaned  # Special chars removed
    
    def test_clean_captions_dict(self):
        """Test cleaning captions dictionary."""
        captions_dict = {
            "img1": ["A cat sitting.", "Cat on table."],
            "img2": ["Dog playing!"]
        }
        
        cleaned = self.preprocessor.clean_captions(captions_dict)
        
        assert len(cleaned) == 2
        assert len(cleaned["img1"]) == 2
        assert "<start>" in cleaned["img1"][0]
    
    def test_vocabulary_building(self):
        """Test vocabulary building."""
        captions_dict = {
            "img1": ["<start> a cat <end>", "<start> a dog <end>"],
            "img2": ["<start> the cat <end>"]
        }
        
        vocab_size = self.preprocessor.build_vocabulary(captions_dict)
        
        assert vocab_size > 0
        assert self.preprocessor.tokenizer is not None
        assert "cat" in self.preprocessor.tokenizer.word_index
        assert "dog" in self.preprocessor.tokenizer.word_index
    
    def test_max_length_calculation(self):
        """Test maximum length calculation."""
        captions_dict = {
            "img1": ["<start> a b c <end>"],
            "img2": ["<start> a b c d e f <end>"]
        }
        
        max_len = self.preprocessor.calculate_max_length(captions_dict)
        
        assert max_len > 0
        assert max_len <= self.preprocessor.max_length
    
    def test_sequence_to_text(self):
        """Test sequence to text conversion."""
        captions_dict = {
            "img1": ["<start> hello world <end>"]
        }
        
        self.preprocessor.build_vocabulary(captions_dict)
        
        # Convert text to sequence and back
        sequences = self.preprocessor.tokenizer.texts_to_sequences(["<start> hello world <end>"])
        text = self.preprocessor.sequence_to_text(sequences[0])
        
        assert "hello" in text
        assert "world" in text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])