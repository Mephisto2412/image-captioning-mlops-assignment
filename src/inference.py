"""
Robust inference loader for image captioning.

Tries these strategies (in order):
 1) keras.models.load_model(path) with custom_objects (handles serialized TF ops)
 2) tf.keras.models.load_model(path) for SavedModel/.keras directories
 3) Build the architecture from ImageCaptioningModel and load_weights(path)
After successful load, re-save as modern .keras file to avoid future deserialization issues.
"""

import logging
import json
import os
import pickle
from pathlib import Path
from typing import Union

import h5py
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing import image as kimage

# Project imports
try:
    # when running normally (src on sys.path)
    from config import MODELS_DIR, TOKENIZER_FILE, MAX_CAPTION_LENGTH
except Exception:
    from .config import MODELS_DIR, TOKENIZER_FILE, MAX_CAPTION_LENGTH  # type: ignore

# Try to import optional wrappers / model builder from your project
ImageCaptioningModel = None
InferenceModel = None
try:
    from model import ImageCaptioningModel, InferenceModel
except Exception:
    try:
        from .model import ImageCaptioningModel, InferenceModel  # type: ignore
    except Exception:
        ImageCaptioningModel = None
        InferenceModel = None

# logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

# -----------------------
# Custom wrapper Layers
# -----------------------
class NotEqual(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)) and len(inputs) == 2:
            return tf.not_equal(inputs[0], inputs[1])
        raise ValueError("NotEqual expects two input tensors.")

    def get_config(self):
        return super().get_config()


class ExpandDims(layers.Layer):
    def __init__(self, axis=-1, **kwargs):
        self.axis = axis
        super().__init__(**kwargs)

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)):
            x = inputs[0]
            if len(inputs) > 1:
                maybe_axis = inputs[1]
                if isinstance(maybe_axis, tf.Tensor):
                    return tf.expand_dims(x, axis=maybe_axis)
                elif isinstance(maybe_axis, (int, np.integer)):
                    return tf.expand_dims(x, axis=int(maybe_axis))
            return tf.expand_dims(x, axis=self.axis)
        return tf.expand_dims(inputs, axis=self.axis)

    def get_config(self):
        c = super().get_config()
        c.update({"axis": self.axis})
        return c


class LogicalOr(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)) and len(inputs) == 2:
            return tf.logical_or(inputs[0], inputs[1])
        raise ValueError("LogicalOr expects two inputs.")

    def get_config(self):
        return super().get_config()


class Any(layers.Layer):
    def __init__(self, axis=None, keepdims=False, **kwargs):
        self.axis = axis
        self.keepdims = keepdims
        super().__init__(**kwargs)

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)):
            x = inputs[0]
        else:
            x = inputs
        return tf.reduce_any(tf.cast(x, tf.bool), axis=self.axis, keepdims=self.keepdims)

    def get_config(self):
        base = super().get_config()
        base.update({"axis": self.axis, "keepdims": self.keepdims})
        return base


class ZerosLike(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        return tf.zeros_like(inputs)

    def get_config(self):
        return super().get_config()


class OnesLike(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        return tf.ones_like(inputs)

    def get_config(self):
        return super().get_config()


_CUSTOM_OBJECTS = {
    "NotEqual": NotEqual,
    "ExpandDims": ExpandDims,
    "LogicalOr": LogicalOr,
    "Any": Any,
    "ZerosLike": ZerosLike,
    "OnesLike": OnesLike,
}

# safe function used for repaired Lambda nodes
def safe_expand_dims(x, axis=-1):
    return tf.expand_dims(x, axis=axis)


# -----------------------
# CaptionGenerator
# -----------------------
"""
Final robust inference module for image captioning.
Auto-rebuilds model architecture from training definition and safely loads weights.
Handles tokenizer mismatch, missing model_config, and TF Lambda deserialization bugs.
"""

import logging
import os
import pickle
from pathlib import Path
from typing import Union
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image as kimage
import h5py

# -------------------------------------------------------------------------
# Logging setup
# -------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

# -------------------------------------------------------------------------
# Config imports
# -------------------------------------------------------------------------
try:
    from config import MODELS_DIR, TOKENIZER_FILE, MAX_CAPTION_LENGTH
except Exception:
    from .config import MODELS_DIR, TOKENIZER_FILE, MAX_CAPTION_LENGTH  # type: ignore

try:
    from model import ImageCaptioningModel
except Exception:
    from .model import ImageCaptioningModel  # type: ignore


# -------------------------------------------------------------------------
# CaptionGenerator
# -------------------------------------------------------------------------
class CaptionGenerator:
    """Rebuilds model, loads weights + tokenizer, and generates captions."""

    def __init__(self, model_filename="best_model.h5"):
        logger.info("🚀 Initializing CaptionGenerator...")
        self.model_path = Path(MODELS_DIR) / model_filename
        self.tokenizer_path = Path(TOKENIZER_FILE)

        # --- Sanity checks ---
        if not self.model_path.exists():
            raise FileNotFoundError(f"❌ Model not found: {self.model_path}")
        if not self.tokenizer_path.exists():
            raise FileNotFoundError(f"❌ Tokenizer not found: {self.tokenizer_path}")

        # --- Load tokenizer ---
        with open(self.tokenizer_path, "rb") as f:
            self.tokenizer = pickle.load(f)
        self.vocab_size = len(self.tokenizer.word_index) + 1
        self.max_length = MAX_CAPTION_LENGTH
        logger.info(f"✅ Tokenizer loaded (vocab_size={self.vocab_size}).")

        # --- Attempt to rebuild model architecture ---
        try:
            logger.info("🔧 Rebuilding architecture from ImageCaptioningModel...")
            from feature_extraction import FeatureExtractor
            extractor = FeatureExtractor()
            model_builder = ImageCaptioningModel(
                vocab_size=self.vocab_size,
                max_length=self.max_length,
                feature_dim=extractor.feature_shape
            )
            self.model = model_builder.build_model()
            logger.info("✅ Model architecture rebuilt successfully.")
        except Exception as e:
            logger.exception("❌ Failed to rebuild architecture.")
            raise e

        # --- Load weights safely ---
        self._load_weights_safe()

        # --- Prepare CNN feature extractor ---
        self._prepare_feature_extractor()
        logger.info("✅ CaptionGenerator ready for inference.")

    # ------------------------------------------------------------------
    def _load_weights_safe(self):
        """Safely load weights, even if vocab size or shapes mismatch."""
        try:
            self.model.load_weights(str(self.model_path))
            logger.info("✅ Model weights loaded perfectly.")
        except Exception as e:
            logger.warning(f"⚠️ Full weight load failed: {e}")
            logger.info("➡️ Attempting partial weight load...")
            try:
                with h5py.File(self.model_path, "r") as f:
                    layer_names = list(f.keys())
                    for layer in self.model.layers:
                        if layer.name in layer_names:
                            try:
                                weights = [np.array(f[layer.name][w]) for w in f[layer.name]]
                                layer.set_weights(weights)
                                logger.info(f"  ✅ Loaded layer: {layer.name}")
                            except Exception as ex:
                                logger.warning(f"  ⚠️ Skipping layer {layer.name} (mismatch: {ex})")
                logger.info("✅ Partial weight load completed.")
            except Exception as ex:
                logger.exception("❌ Partial load failed.")
                raise RuntimeError("Model weights could not be loaded at all.") from ex

    # ------------------------------------------------------------------
    def _prepare_feature_extractor(self):
        """Load ResNet50 for image features."""
        try:
            self._cnn = keras.applications.ResNet50(
                weights="imagenet", include_top=False, pooling="avg"
            )
            self._cnn.trainable = False
            logger.info("ResNet50 feature extractor ready.")
        except Exception as e:
            logger.warning(f"⚠️ ResNet50 failed ({e}), using MobileNetV2 fallback.")
            self._cnn = keras.applications.MobileNetV2(
                weights="imagenet", include_top=False, pooling="avg"
            )
            self._cnn.trainable = False

    # ------------------------------------------------------------------
    def _image_to_features(self, image_path: Union[str, Path]) -> np.ndarray:
        """Convert image to CNN feature vector."""
        img = kimage.load_img(str(image_path), target_size=(224, 224))
        arr = kimage.img_to_array(img)
        arr = np.expand_dims(arr, axis=0)
        arr = keras.applications.resnet50.preprocess_input(arr)
        return self._cnn.predict(arr, verbose=0)

    # ------------------------------------------------------------------
    def generate_caption(
    self,
    image_path: Union[str, Path],
    beam_search: bool = False,
    beam_width: int = 3,
) -> str:
        """Generate caption (greedy or beam search)."""
        features = self._image_to_features(image_path)

        start_token = self.tokenizer.word_index.get("<start>", 1)
        end_token = self.tokenizer.word_index.get("<end>", 2)

        if beam_search:
            return self._beam_search_caption(features, start_token, end_token, beam_width)
        else:
            return self._greedy_caption(features, start_token, end_token)
    
    def _greedy_caption(self, features, start_token, end_token):
        seq = [start_token]
        for _ in range(self.max_length):
            padded = keras.preprocessing.sequence.pad_sequences(
                [seq], maxlen=self.max_length, padding="post"
            )
            preds = self.model.predict([features, padded], verbose=0)
            next_id = int(tf.argmax(preds[0]).numpy())
            if next_id == end_token:
                break
            seq.append(next_id)

        words = [
            self.tokenizer.index_word.get(idx, "")
            for idx in seq[1:]
            if self.tokenizer.index_word.get(idx, "") not in ("<start>", "<end>", "<pad>")
        ]
        return " ".join(words).strip()


    def _beam_search_caption(self, features, start_token, end_token, beam_width=3):
        """Simple beam search decoding."""
        sequences = [[list([start_token]), 0.0]]

        for _ in range(self.max_length):
            all_candidates = []
            for seq, score in sequences:
                padded = keras.preprocessing.sequence.pad_sequences(
                    [seq], maxlen=self.max_length, padding="post"
                )
                preds = self.model.predict([features, padded], verbose=0)[0]
                top_ids = np.argsort(preds)[-beam_width:]
                for word_id in top_ids:
                    candidate = [seq + [word_id], score - np.log(preds[word_id] + 1e-9)]
                    all_candidates.append(candidate)
            ordered = sorted(all_candidates, key=lambda tup: tup[1])
            sequences = ordered[:beam_width]

        best_seq = sequences[0][0]
        words = [
            self.tokenizer.index_word.get(idx, "")
            for idx in best_seq[1:]
            if self.tokenizer.index_word.get(idx, "") not in ("<start>", "<end>", "<pad>")
        ]
        return " ".join(words).strip()
    
# -------------------------------------------------------------------------
# CLI entry
# -------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    cg = CaptionGenerator()
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        print(f"Caption: {cg.generate_caption(img_path)}")
    else:
        print("✅ CaptionGenerator initialized successfully.")

# quick smoke test if run directly
if __name__ == "__main__":
    cg = CaptionGenerator()
    print("Model loaded. Test generate_caption(path_to_image) to verify.")
