"""Training script with MLflow tracking."""

import argparse
import numpy as np
import mlflow
import mlflow.keras
from tensorflow import keras
from tqdm import tqdm

from config import (
    CAPTIONS_FILE, FEATURES_FILE, MODELS_DIR, TOKENIZER_FILE,
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME,
    BATCH_SIZE, EPOCHS, LEARNING_RATE
)

from data_preprocessing import CaptionPreprocessor, create_data_splits
from feature_extraction import FeatureExtractor
from model import ImageCaptioningModel

import tensorflow as tf
from tensorflow.keras import mixed_precision

# 1️⃣ Detect GPU and enable mixed precision
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f" GPU detected: {gpus}")
    mixed_precision.set_global_policy("mixed_float16")
else:
    print(" No GPU found — running on CPU (expect slower training).")

def create_data_generator(image_ids, captions_dict, features_dict, 
                          preprocessor, max_length, batch_size=32):
    """Create batch data generator."""
    
    while True:
        # Shuffle image IDs
        np.random.shuffle(image_ids)
        
        X_images_batch = []
        X_captions_batch = []
        y_batch = []
        
        for img_id in image_ids:
            if img_id not in features_dict:
                continue
            
            # Get image features
            img_features = features_dict[img_id]
            
            # Get captions
            captions = captions_dict[img_id]
            
            for caption in captions:
                # Convert to sequence
                sequence = preprocessor.tokenizer.texts_to_sequences([caption])[0]
                
                # Create input-output pairs
                for i in range(1, len(sequence)):
                    # Input sequence
                    in_seq = sequence[:i]
                    in_seq_padded = np.zeros(max_length)
                    in_seq_padded[:len(in_seq)] = in_seq
                    
                    # Output word
                    out_word = sequence[i]
                    
                    # Add to batch
                    X_images_batch.append(img_features)
                    X_captions_batch.append(in_seq_padded)
                    y_batch.append(out_word)
                    
                    # Yield batch when ready
                    if len(X_images_batch) >= batch_size:
                        yield (
                            (np.array(X_images_batch), np.array(X_captions_batch)),
                            np.array(y_batch)
                        )
                        X_images_batch = []
                        X_captions_batch = []
                        y_batch = []


def calculate_steps(image_ids, captions_dict, batch_size):
    """Calculate number of steps per epoch."""
    total_samples = 0
    for img_id in image_ids:
        if img_id in captions_dict:
            for caption in captions_dict[img_id]:
                # Each caption generates multiple samples
                total_samples += len(caption.split()) - 1
    
    steps = max(total_samples // batch_size, 1)
    return steps


def train_model(epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE):
    """Main training function with MLflow tracking."""
    
    # Set MLflow tracking URI
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    
    # Start MLflow run
    with mlflow.start_run():
        
        # Log parameters
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("learning_rate", learning_rate)
        
        print("Loading and preprocessing data...")
        
        # Load captions
        preprocessor = CaptionPreprocessor()
        captions_dict = preprocessor.load_captions(CAPTIONS_FILE)
        cleaned_captions = preprocessor.clean_captions(captions_dict)
        
        # Build vocabulary
        vocab_size = preprocessor.build_vocabulary(cleaned_captions)
        max_length = preprocessor.calculate_max_length(cleaned_captions)
        
        # Save tokenizer
        preprocessor.save_tokenizer(TOKENIZER_FILE)
        
        # Log preprocessing params
        mlflow.log_param("vocab_size", vocab_size)
        mlflow.log_param("max_length", max_length)
        
        # Load features
        extractor = FeatureExtractor()
        features_dict = extractor.load_features(FEATURES_FILE)
        
        # Create data splits
        train_ids, val_ids, test_ids = create_data_splits(cleaned_captions)
        
        mlflow.log_param("train_samples", len(train_ids))
        mlflow.log_param("val_samples", len(val_ids))
        mlflow.log_param("test_samples", len(test_ids))
        
        print(f"\nBuilding model...")
        
        # Create model
        model_builder = ImageCaptioningModel(
            vocab_size=vocab_size,
            max_length=max_length,
            feature_dim=extractor.feature_shape
        )
        
        model = model_builder.build_model()
        model = model_builder.compile_model(learning_rate=learning_rate)
        
        print(model.summary())
        
        # Calculate steps
        train_steps = calculate_steps(train_ids, cleaned_captions, batch_size)
        val_steps = calculate_steps(val_ids, cleaned_captions, batch_size)
        
        print(f"\nTraining steps per epoch: {train_steps}")
        print(f"Validation steps per epoch: {val_steps}")
        
        # Create generators
        train_generator = create_data_generator(
            train_ids, cleaned_captions, features_dict,
            preprocessor, max_length, batch_size
        )
        
        val_generator = create_data_generator(
            val_ids, cleaned_captions, features_dict,
            preprocessor, max_length, batch_size
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                MODELS_DIR / 'best_model.h5',
                save_best_only=True,
                monitor='val_loss',
                mode='min',
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        print(f"\nStarting training for {epochs} epochs...")
        
        # Train model
        history = model.fit(
            train_generator,
            steps_per_epoch=train_steps,
            validation_data=val_generator,
            validation_steps=val_steps,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        # Log metrics
        for epoch, (loss, acc, val_loss, val_acc) in enumerate(zip(
            history.history['loss'],
            history.history['accuracy'],
            history.history['val_loss'],
            history.history['val_accuracy']
        )):
            mlflow.log_metric("train_loss", loss, step=epoch)
            mlflow.log_metric("train_accuracy", acc, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_accuracy", val_acc, step=epoch)
        
        # Save final model
        model_path = MODELS_DIR / 'final_model.h5'
        model.save(model_path)
        
        # Log model to MLflow
        mlflow.keras.log_model(model, "model")
        
        # Log artifacts
        mlflow.log_artifact(str(TOKENIZER_FILE))
        mlflow.log_artifact(str(model_path))
        
        print(f"\nTraining complete!")
        print(f"Model saved to {model_path}")
        print(f"Best validation loss: {min(history.history['val_loss']):.4f}")
        
        return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train image captioning model')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=LEARNING_RATE, help='Learning rate')
    
    args = parser.parse_args()
    
    # Train model
    model, history = train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )