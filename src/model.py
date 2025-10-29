"""CNN + LSTM model for image captioning."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50

from config import (
    EMBEDDING_DIM, LSTM_UNITS, VOCAB_SIZE, 
    MAX_CAPTION_LENGTH, DENSE_DIM
)


class ImageCaptioningModel:
    """Combined CNN-LSTM model for image captioning."""
    
    def __init__(self, vocab_size, max_length, embedding_dim=EMBEDDING_DIM, 
                 lstm_units=LSTM_UNITS, feature_dim=2048):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.feature_dim = feature_dim
        self.model = None
        
    def build_model(self):
        """Build the CNN-LSTM captioning model."""
        
        # Image feature input (from CNN)
        image_input = layers.Input(shape=(self.feature_dim,), name='image_input')
        
        # Process image features
        image_features = layers.Dense(self.embedding_dim, activation='relu')(image_input)
        image_features = layers.Dropout(0.3)(image_features)
        image_features = layers.RepeatVector(1)(image_features)
        
        # Caption sequence input
        caption_input = layers.Input(shape=(self.max_length,), name='caption_input')
        
        # Embedding layer for captions
        caption_embedding = layers.Embedding(
            input_dim=self.vocab_size,
            output_dim=self.embedding_dim,
            mask_zero=True
        )(caption_input)
        caption_embedding = layers.Dropout(0.3)(caption_embedding)
        
        # Concatenate image features with caption embeddings
        combined = layers.Concatenate(axis=1)([image_features, caption_embedding])
        
        # LSTM layers
        lstm_out = layers.LSTM(self.lstm_units, return_sequences=True)(combined)
        lstm_out = layers.Dropout(0.3)(lstm_out)
        lstm_out = layers.LSTM(self.lstm_units, return_sequences=False)(lstm_out)
        
        # Dense layers for prediction
        dense = layers.Dense(DENSE_DIM, activation='relu')(lstm_out)
        dense = layers.Dropout(0.3)(dense)
        output = layers.Dense(self.vocab_size, activation='softmax', name='output')(dense)
        
        # Create model
        self.model = Model(
            inputs=[image_input, caption_input],
            outputs=output,
            name='image_captioning_model'
        )
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """Compile the model with optimizer and loss."""
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def summary(self):
        """Print model summary."""
        if self.model:
            return self.model.summary()
        else:
            print("Model not built yet. Call build_model() first.")
    
    def save_model(self, filepath):
        """Save model to disk."""
        if self.model:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
        else:
            print("No model to save. Build the model first.")
    
    def load_model(self, filepath):
        """Load model from disk."""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model


class InferenceModel:
    """Model for generating captions during inference."""
    
    def __init__(self, trained_model, tokenizer, max_length):
        self.model = trained_model
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Get start token index
        self.start_token = tokenizer.word_index.get('<start>', 1)
        self.end_token = tokenizer.word_index.get('<end>', 2)
    
    def predict_caption(self, image_features, max_length=None):
        """Generate caption for given image features using greedy search."""
        if max_length is None:
            max_length = self.max_length
        
        # Start with the start token
        caption = [self.start_token]
        
        for _ in range(max_length):
            # Pad sequence to max length
            sequence = tf.keras.preprocessing.sequence.pad_sequences(
                [caption], maxlen=self.max_length, padding='post'
            )
            
            # Predict next word
            predictions = self.model.predict(
                [image_features.reshape(1, -1), sequence],
                verbose=0
            )
            
            # Get word with highest probability
            predicted_id = tf.argmax(predictions[0]).numpy()
            
            # Check for end token
            if predicted_id == self.end_token:
                break
            
            # Append to caption
            caption.append(predicted_id)
        
        # Convert indices to words
        caption_text = []
        for idx in caption[1:]:  # Skip start token
            word = self.tokenizer.index_word.get(idx, '')
            if word and word != '<end>':
                caption_text.append(word)
        
        return ' '.join(caption_text)
    
    def predict_caption_beam_search(self, image_features, beam_width=3, max_length=None):
        """Generate caption using beam search."""
        if max_length is None:
            max_length = self.max_length
        
        # Initialize beam with start token
        sequences = [[self.start_token]]
        scores = [0.0]
        
        for _ in range(max_length):
            all_candidates = []
            
            for i, seq in enumerate(sequences):
                # Pad sequence
                padded_seq = tf.keras.preprocessing.sequence.pad_sequences(
                    [seq], maxlen=self.max_length, padding='post'
                )
                
                # Predict next word probabilities
                predictions = self.model.predict(
                    [image_features.reshape(1, -1), padded_seq],
                    verbose=0
                )[0]
                
                # Get top beam_width predictions
                top_indices = tf.argsort(predictions, direction='DESCENDING')[:beam_width].numpy()
                
                for idx in top_indices:
                    candidate = [seq + [idx], scores[i] + tf.math.log(predictions[idx]).numpy()]
                    all_candidates.append(candidate)
            
            # Select top beam_width sequences
            ordered = sorted(all_candidates, key=lambda x: x[1], reverse=True)
            sequences = [seq for seq, score in ordered[:beam_width]]
            scores = [score for seq, score in ordered[:beam_width]]
            
            # Check if all sequences ended
            if all(seq[-1] == self.end_token for seq in sequences):
                break
        
        # Get best sequence
        best_sequence = sequences[0]
        
        # Convert to text
        caption_text = []
        for idx in best_sequence[1:]:  # Skip start token
            word = self.tokenizer.index_word.get(idx, '')
            if word and word not in ['<start>', '<end>', '<pad>']:
                caption_text.append(word)
        
        return ' '.join(caption_text)


def create_captioning_model(vocab_size, max_length):
    """Create and compile the image captioning model."""
    model_builder = ImageCaptioningModel(
        vocab_size=vocab_size,
        max_length=max_length
    )
    
    model = model_builder.build_model()
    model = model_builder.compile_model()
    
    return model


if __name__ == "__main__":
    # Test model creation
    print("Creating image captioning model...")
    
    vocab_size = 5000
    max_length = 40
    
    model_builder = ImageCaptioningModel(vocab_size, max_length)
    model = model_builder.build_model()
    model = model_builder.compile_model()
    
    print("\nModel created successfully!")
    model_builder.summary()