"""Training pipeline using sklearn Pipeline concept."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
import pickle


class DataLoader(BaseEstimator, TransformerMixin):
    """Load captions and image features."""
    
    def __init__(self, captions_file, features_file):
        self.captions_file = captions_file
        self.features_file = features_file
        
    def fit(self, X=None, y=None):
        return self
    
    def transform(self, X=None):
        from src.data_preprocessing import CaptionPreprocessor
        from src.feature_extraction import FeatureExtractor
        
        # Load captions
        preprocessor = CaptionPreprocessor()
        captions_dict = preprocessor.load_captions(self.captions_file)
        
        # Load features
        extractor = FeatureExtractor()
        features_dict = extractor.load_features(self.features_file)
        
        return {'captions': captions_dict, 'features': features_dict}


class CaptionCleaner(BaseEstimator, TransformerMixin):
    """Clean and preprocess captions."""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        from src.data_preprocessing import CaptionPreprocessor
        
        preprocessor = CaptionPreprocessor()
        captions_dict = X['captions']
        
        cleaned_captions = preprocessor.clean_captions(captions_dict)
        
        X['captions'] = cleaned_captions
        X['preprocessor'] = preprocessor
        
        return X


class VocabularyBuilder(BaseEstimator, TransformerMixin):
    """Build vocabulary from captions."""
    
    def __init__(self, vocab_size=5000):
        self.vocab_size = vocab_size
        
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        preprocessor = X['preprocessor']
        captions_dict = X['captions']
        
        vocab_size = preprocessor.build_vocabulary(captions_dict)
        max_length = preprocessor.calculate_max_length(captions_dict)
        
        X['vocab_size'] = vocab_size
        X['max_length'] = max_length
        
        return X


class DataGenerator(BaseEstimator, TransformerMixin):
    """Create training data generator."""
    
    def __init__(self, batch_size=32):
        self.batch_size = batch_size
        
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        """Prepare data for training."""
        import numpy as np
        
        captions_dict = X['captions']
        features_dict = X['features']
        preprocessor = X['preprocessor']
        max_length = X['max_length']
        
        # Prepare training data
        image_ids = list(captions_dict.keys())
        
        def generator():
            """Data generator for training."""
            while True:
                np.random.shuffle(image_ids)
                
                for img_id in image_ids:
                    if img_id not in features_dict:
                        continue
                    
                    # Get image features
                    img_features = features_dict[img_id]
                    
                    # Get captions for this image
                    captions = captions_dict[img_id]
                    
                    for caption in captions:
                        # Convert caption to sequence
                        sequence = preprocessor.tokenizer.texts_to_sequences([caption])[0]
                        
                        # Create input-output pairs
                        for i in range(1, len(sequence)):
                            # Input: image + partial caption
                            in_seq = sequence[:i]
                            
                            # Pad input sequence
                            in_seq = np.pad(
                                in_seq,
                                (0, max_length - len(in_seq)),
                                mode='constant'
                            )
                            
                            # Output: next word
                            out_word = sequence[i]
                            
                            yield img_features, in_seq, out_word
        
        X['generator'] = generator
        
        return X


class TrainingPipeline:
    """Complete training pipeline."""
    
    def __init__(self, captions_file, features_file, vocab_size=5000, batch_size=32):
        self.pipeline = Pipeline([
            ('loader', DataLoader(captions_file, features_file)),
            ('cleaner', CaptionCleaner()),
            ('vocab_builder', VocabularyBuilder(vocab_size)),
            ('data_generator', DataGenerator(batch_size))
        ])
        
    def run(self):
        """Execute the pipeline."""
        print("Running training pipeline...")
        result = self.pipeline.fit_transform(None)
        print("Pipeline completed successfully!")
        return result


if __name__ == "__main__":
    from src.config import CAPTIONS_FILE, FEATURES_FILE
    
    # Create and run pipeline
    pipeline = TrainingPipeline(
        captions_file=CAPTIONS_FILE,
        features_file=FEATURES_FILE,
        vocab_size=5000,
        batch_size=32
    )
    
    result = pipeline.run()
    
    print("\nPipeline results:")
    print(f"Vocabulary size: {result['vocab_size']}")
    print(f"Max caption length: {result['max_length']}")
    print(f"Number of images: {len(result['captions'])}")