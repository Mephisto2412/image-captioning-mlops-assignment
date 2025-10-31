"""Flask web application for image captioning."""

import os
import sys
import logging
from pathlib import Path
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename

# ------------------------------------------------------------------------------
# ✅ Fix 1: Ensure imports resolve to your src/ directory only
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))  # Highest priority

# ------------------------------------------------------------------------------
# Imports from your project (not OpenCV)
# ------------------------------------------------------------------------------
from inference import CaptionGenerator
from config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG

# ------------------------------------------------------------------------------
# Flask App Configuration
# ------------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
app.config["UPLOAD_FOLDER"] = BASE_DIR / "uploads"
app.config["UPLOAD_FOLDER"].mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}
caption_generator = None  # Lazy loading


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_caption_generator():
    """Lazy load the CaptionGenerator."""
    global caption_generator
    if caption_generator is None:
        try:
            logger.info("Initializing caption generator...")
            caption_generator = CaptionGenerator()
            logger.info("✅ Caption generator initialized successfully.")
        except Exception as e:
            logger.error(f"❌ Failed to initialize caption generator: {e}")
            raise
    return caption_generator


# ------------------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------------------
@app.route("/")
def index():
    """Main HTML page."""
    return render_template("index.html")


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "service": "image-captioning-api"})


@app.route("/api/caption", methods=["POST"])
def generate_caption():
    """Generate a caption for a single uploaded image."""
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Unsupported file type"}), 400

        filename = secure_filename(file.filename)
        filepath = app.config["UPLOAD_FOLDER"] / filename
        file.save(filepath)

        generator = get_caption_generator()
        use_beam_search = request.form.get("beam_search", "false").lower() == "true"
        beam_width = int(request.form.get("beam_width", 3))

        caption = generator.generate_caption(
            filepath, beam_search=use_beam_search, beam_width=beam_width
        )

        filepath.unlink(missing_ok=True)
        return jsonify({"success": True, "caption": caption, "filename": filename})

    except Exception as e:
        logger.exception("Error generating caption")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/caption/batch", methods=["POST"])
def generate_captions_batch():
    """Generate captions for multiple images."""
    try:
        if "images" not in request.files:
            return jsonify({"error": "No image files provided"}), 400

        files = request.files.getlist("images")
        if not files:
            return jsonify({"error": "No files selected"}), 400

        results = []
        generator = get_caption_generator()

        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = app.config["UPLOAD_FOLDER"] / filename
                file.save(filepath)

                caption = generator.generate_caption(filepath)
                results.append({"filename": filename, "caption": caption})
                filepath.unlink(missing_ok=True)

        return jsonify({"success": True, "results": results, "count": len(results)})

    except Exception as e:
        logger.exception("Batch caption generation error")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/info")
def model_info():
    """Return model metadata."""
    try:
        generator = get_caption_generator()
        return jsonify({
            "vocab_size": len(generator.preprocessor.tokenizer.word_index),
            "max_length": generator.preprocessor.max_length,
            "model_loaded": True
        })
    except Exception as e:
        return jsonify({"model_loaded": False, "error": str(e)})


# ------------------------------------------------------------------------------
# Entry Point
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        from waitress import serve
        logger.info(f"✅ Starting production server on {FLASK_HOST}:{FLASK_PORT}")
        serve(app, host=FLASK_HOST, port=FLASK_PORT)
    except ImportError:
        logger.info(f"⚙️ Starting Flask development server on {FLASK_HOST}:{FLASK_PORT}")
        app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
