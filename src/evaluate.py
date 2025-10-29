"""Model evaluation script with BLEU score calculation."""

import numpy as np
from tensorflow import keras
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
import mlflow

from config import (
    CAPTIONS_FILE, FEATURES_FILE, MODELS_DIR, TOKENIZER_FILE,
    MLFLOW_TRACKING_URI
)
from data_preprocessing import CaptionPreprocessor, create_data_splits
from feature_extraction import FeatureExtractor
from model import InferenceModel


def calculate_bleu_scores(references, hypotheses):
    """Calculate BLEU scores."""
    
    # BLEU-1 to BLEU-4
    weights_list = [
        (1.0, 0, 0, 0),  # BLEU-1
        (0.5, 0.5, 0, 0),  # BLEU-2
        (0.33, 0.33, 0.33, 0),  # BLEU-3
        (0.25, 0.25, 0.25, 0.25)  # BLEU-4
    ]
    
    bleu_scores = {}
    
    for i, weights in enumerate(weights_list, 1):
        scores = []
        for ref, hyp in zip(references, hypotheses):
            # BLEU expects references as list of lists
            ref_tokens = [ref.split()]
            hyp_tokens = hyp.split()
            
            try:
                score = sentence_bleu(ref_tokens, hyp_tokens, weights=weights)
                scores.append(score)
            except:
                scores.append(0.0)
        
        bleu_scores[f'BLEU-{i}'] = np.mean(scores)
    
    return bleu_scores


def evaluate_model(model_path=None):
    """Evaluate the trained model."""
    
    if model_path is None:
        model_path = MODELS_DIR / 'best_model.h5'
    
    print("Loading model and data...")
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Load preprocessor
    preprocessor = CaptionPreprocessor()
    preprocessor.load_tokenizer(TOKENIZER_FILE)
    
    # Load captions
    captions_dict = preprocessor.load_captions(CAPTIONS_FILE)
    cleaned_captions = preprocessor.clean_captions(captions_dict)
    
    # Load features
    extractor = FeatureExtractor()
    features_dict = extractor.load_features(FEATURES_FILE)
    
    # Get test split
    _, _, test_ids = create_data_splits(cleaned_captions)
    
    print(f"Evaluating on {len(test_ids)} test images...")
    
    # Create inference model
    inference_model = InferenceModel(
        model, 
        preprocessor.tokenizer,
        preprocessor.max_length
    )
    
    # Generate captions and collect for evaluation
    references = []
    hypotheses = []
    
    for img_id in test_ids[:100]:  # Evaluate on first 100 test images
        if img_id not in features_dict:
            continue
        
        # Get image features
        img_features = features_dict[img_id]
        
        # Generate caption
        generated_caption = inference_model.predict_caption(img_features)
        
        # Get reference captions (use first one)
        reference_caption = cleaned_captions[img_id][0]
        
        # Remove start/end tokens
        reference_caption = reference_caption.replace('<start>', '').replace('<end>', '').strip()
        
        references.append(reference_caption)
        hypotheses.append(generated_caption)
    
    print("\nCalculating BLEU scores...")
    bleu_scores = calculate_bleu_scores(references, hypotheses)
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    for metric, score in bleu_scores.items():
        print(f"{metric}: {score:.4f}")
    
    # Show some examples
    print("\n" + "="*50)
    print("SAMPLE PREDICTIONS")
    print("="*50)
    
    for i in range(min(5, len(references))):
        print(f"\nImage {i+1}:")
        print(f"Reference: {references[i]}")
        print(f"Generated: {hypotheses[i]}")
    
    # Log to MLflow if available
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        
        with mlflow.start_run():
            for metric, score in bleu_scores.items():
                mlflow.log_metric(metric, score)
            
            # Log sample predictions
            for i in range(min(5, len(references))):
                mlflow.log_text(
                    f"Ref: {references[i]}\nGen: {hypotheses[i]}\n",
                    f"sample_prediction_{i}.txt"
                )
    except Exception as e:
        print(f"\nWarning: Could not log to MLflow: {e}")
    
    return bleu_scores, references, hypotheses


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate image captioning model')
    parser.add_argument('--model-path', type=str, default=None, 
                       help='Path to model file')
    
    args = parser.parse_args()
    
    # Evaluate model
    scores, refs, hyps = evaluate_model(args.model_path)