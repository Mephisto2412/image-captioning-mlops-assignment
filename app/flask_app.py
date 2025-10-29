"""Flask web application for image captioning."""

import os
import sys
from pathlib import Path
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.inference import CaptionGenerator
from src.config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = Path(__file__).parent / 'uploads'
app.config['UPLOAD_FOLDER'].mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Initialize caption generator (lazy loading)
caption_generator = None


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_caption_generator():
    """Lazy load caption generator."""
    global caption_generator
    
    if caption_generator is None:
        try:
            logger.info("Initializing caption generator...")
            caption_generator = CaptionGenerator()
            logger.info("Caption generator initialized successfully!")
        except Exception as e:
            logger.error(f"Failed to initialize caption generator: {e}")
            raise
    
    return caption_generator


@app.route('/')
def index():
    """Render main page."""
    return render_template('index.html')


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'service': 'image-captioning-api'
    })


@app.route('/api/caption', methods=['POST'])
def generate_caption():
    """Generate caption for uploaded image."""
    
    try:
        # Check if file is in request
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check if file is allowed
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        filepath = app.config['UPLOAD_FOLDER'] / filename
        file.save(filepath)
        
        logger.info(f"Processing image: {filename}")
        
        # Generate caption
        generator = get_caption_generator()
        
        # Get beam search parameter
        use_beam_search = request.form.get('beam_search', 'false').lower() == 'true'
        beam_width = int(request.form.get('beam_width', 3))
        
        caption = generator.generate_caption(
            filepath,
            beam_search=use_beam_search,
            beam_width=beam_width
        )
        
        logger.info(f"Generated caption: {caption}")
        
        # Clean up uploaded file
        filepath.unlink()
        
        return jsonify({
            'success': True,
            'caption': caption,
            'filename': filename
        })
    
    except Exception as e:
        logger.error(f"Error generating caption: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/caption/batch', methods=['POST'])
def generate_captions_batch():
    """Generate captions for multiple images."""
    
    try:
        # Check if files are in request
        if 'images' not in request.files:
            return jsonify({'error': 'No image files provided'}), 400
        
        files = request.files.getlist('images')
        
        if not files:
            return jsonify({'error': 'No files selected'}), 400
        
        # Process images
        results = []
        generator = get_caption_generator()
        
        for file in files:
            if file and allowed_file(file.filename):
                # Save file
                filename = secure_filename(file.filename)
                filepath = app.config['UPLOAD_FOLDER'] / filename
                file.save(filepath)
                
                # Generate caption
                caption = generator.generate_caption(filepath)
                
                results.append({
                    'filename': filename,
                    'caption': caption
                })
                
                # Clean up
                filepath.unlink()
        
        return jsonify({
            'success': True,
            'results': results,
            'count': len(results)
        })
    
    except Exception as e:
        logger.error(f"Error in batch processing: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/info')
def model_info():
    """Get model information."""
    
    try:
        generator = get_caption_generator()
        
        return jsonify({
            'vocab_size': len(generator.preprocessor.tokenizer.word_index),
            'max_length': generator.preprocessor.max_length,
            'model_loaded': True
        })
    
    except Exception as e:
        return jsonify({
            'model_loaded': False,
            'error': str(e)
        })


if __name__ == '__main__':
    # Use waitress for production
    try:
        from waitress import serve
        logger.info(f"Starting server with Waitress on {FLASK_HOST}:{FLASK_PORT}")
        serve(app, host=FLASK_HOST, port=FLASK_PORT)
    except ImportError:
        # Fallback to Flask development server
        logger.info(f"Starting Flask development server on {FLASK_HOST}:{FLASK_PORT}")
        app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)