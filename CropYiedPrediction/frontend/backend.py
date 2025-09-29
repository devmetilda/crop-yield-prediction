"""
Flask Backend for Crop Yield Prediction Frontend
===============================================
RESTful API to connect the HTML/JS frontend with the Python prediction service.
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import sys
import os
import traceback
from datetime import datetime

# Add parent directory to path to import prediction service
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from prediction_service import CropYieldPredictor
    PREDICTOR_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import prediction service: {e}")
    PREDICTOR_AVAILABLE = False

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Initialize predictor
predictor = None
if PREDICTOR_AVAILABLE:
    try:
        predictor = CropYieldPredictor()
        print("✅ Prediction service initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize prediction service: {e}")
        predictor = None

@app.route('/')
def serve_frontend():
    """Serve the main HTML file"""
    return send_from_directory('.', 'index.html')

@app.route('/<path:filename>')
def serve_static(filename):
    """Serve static files (CSS, JS, images)"""
    return send_from_directory('.', filename)

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'predictor_available': predictor is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/model-info', methods=['GET'])
def get_model_info():
    """Get model information"""
    try:
        if predictor is None:
            return jsonify({
                'error': 'Prediction service not available',
                'details': 'Model artifacts not found or failed to load'
            }), 503
        
        model_info = predictor.get_model_info()
        return jsonify({
            'success': True,
            'data': model_info
        })
        
    except Exception as e:
        return jsonify({
            'error': 'Failed to get model information',
            'details': str(e)
        }), 500

@app.route('/api/predict', methods=['POST'])
def predict_single():
    """Single prediction endpoint"""
    try:
        if predictor is None:
            return jsonify({
                'error': 'Prediction service not available',
                'details': 'Model artifacts not found or failed to load'
            }), 503
        
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({
                'error': 'No data provided',
                'details': 'Request body must contain JSON data'
            }), 400
        
        # Validate required fields
        required_fields = ['crop', 'year', 'production', 'area']
        missing_fields = [field for field in required_fields if field not in data]
        
        if missing_fields:
            return jsonify({
                'error': 'Missing required fields',
                'details': f'Missing fields: {", ".join(missing_fields)}'
            }), 400
        
        # Extract and validate data
        crop = str(data['crop']).strip()
        year = int(data['year'])
        production = float(data['production'])
        area = float(data['area'])
        
        # Basic validation
        if not crop:
            return jsonify({
                'error': 'Invalid crop',
                'details': 'Crop name cannot be empty'
            }), 400
        
        if year < 2000 or year > 2030:
            return jsonify({
                'error': 'Invalid year',
                'details': 'Year must be between 2000 and 2030'
            }), 400
        
        if production <= 0 or area <= 0:
            return jsonify({
                'error': 'Invalid values',
                'details': 'Production and area must be positive numbers'
            }), 400
        
        # Make prediction
        result = predictor.predict_single(crop, year, production, area)
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except ValueError as e:
        return jsonify({
            'error': 'Invalid input data',
            'details': str(e)
        }), 400
        
    except Exception as e:
        print(f"Prediction error: {e}")
        print(traceback.format_exc())
        return jsonify({
            'error': 'Prediction failed',
            'details': str(e)
        }), 500

@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    """Batch prediction endpoint"""
    try:
        if predictor is None:
            return jsonify({
                'error': 'Prediction service not available',
                'details': 'Model artifacts not found or failed to load'
            }), 503
        
        # Get request data
        data = request.get_json()
        
        if not data or 'data' not in data:
            return jsonify({
                'error': 'No data provided',
                'details': 'Request body must contain "data" field with array of predictions'
            }), 400
        
        batch_data = data['data']
        
        if not isinstance(batch_data, list) or len(batch_data) == 0:
            return jsonify({
                'error': 'Invalid batch data',
                'details': 'Data must be a non-empty array'
            }), 400
        
        # Convert to DataFrame
        try:
            df = pd.DataFrame(batch_data)
        except Exception as e:
            return jsonify({
                'error': 'Invalid data format',
                'details': f'Could not convert data to DataFrame: {str(e)}'
            }), 400
        
        # Validate required columns
        required_columns = ['Crop', 'Year', 'Production', 'Area']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            return jsonify({
                'error': 'Missing required columns',
                'details': f'Missing columns: {", ".join(missing_columns)}'
            }), 400
        
        # Make batch prediction
        results = predictor.predict_batch(df)
        
        return jsonify({
            'success': True,
            'data': results,
            'count': len(results)
        })
        
    except Exception as e:
        print(f"Batch prediction error: {e}")
        print(traceback.format_exc())
        return jsonify({
            'error': 'Batch prediction failed',
            'details': str(e)
        }), 500

@app.route('/api/crops', methods=['GET'])
def get_available_crops():
    """Get list of available crop types"""
    try:
        if predictor is None or predictor.label_encoder is None:
            # Return default crop list if predictor not available
            default_crops = [
                'Rice', 'Wheat', 'Maize', 'Sugarcane', 'Cotton(lint)', 
                'Groundnut', 'Soyabean', 'Gram', 'Arhar', 'Jowar',
                'Bajra', 'Barley', 'Ragi', 'Sunflower', 'Safflower'
            ]
            return jsonify({
                'success': True,
                'data': default_crops,
                'source': 'default'
            })
        
        # Get crops from trained model
        crops = list(predictor.label_encoder.classes_)
        # Clean crop names (remove extra spaces)
        crops = [crop.strip() for crop in crops]
        
        return jsonify({
            'success': True,
            'data': crops,
            'source': 'model'
        })
        
    except Exception as e:
        return jsonify({
            'error': 'Failed to get crop list',
            'details': str(e)
        }), 500

@app.route('/api/validate', methods=['POST'])
def validate_prediction_data():
    """Validate prediction data without making prediction"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'valid': False,
                'errors': ['No data provided']
            })
        
        errors = []
        
        # Validate crop
        if 'crop' not in data or not data['crop']:
            errors.append('Crop is required')
        
        # Validate year
        if 'year' not in data:
            errors.append('Year is required')
        else:
            try:
                year = int(data['year'])
                if year < 2000 or year > 2030:
                    errors.append('Year must be between 2000 and 2030')
            except (ValueError, TypeError):
                errors.append('Year must be a valid number')
        
        # Validate production
        if 'production' not in data:
            errors.append('Production is required')
        else:
            try:
                production = float(data['production'])
                if production <= 0:
                    errors.append('Production must be a positive number')
            except (ValueError, TypeError):
                errors.append('Production must be a valid number')
        
        # Validate area
        if 'area' not in data:
            errors.append('Area is required')
        else:
            try:
                area = float(data['area'])
                if area <= 0:
                    errors.append('Area must be a positive number')
            except (ValueError, TypeError):
                errors.append('Area must be a valid number')
        
        return jsonify({
            'valid': len(errors) == 0,
            'errors': errors
        })
        
    except Exception as e:
        return jsonify({
            'valid': False,
            'errors': [f'Validation error: {str(e)}']
        })

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'error': 'Not found',
        'details': 'The requested resource was not found'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        'error': 'Internal server error',
        'details': 'An unexpected error occurred'
    }), 500

if __name__ == '__main__':
    print("=" * 60)
    print("🌾 CROP YIELD PREDICTION FRONTEND SERVER")
    print("=" * 60)
    print(f"Predictor Available: {'✅ Yes' if predictor else '❌ No'}")
    print(f"Server starting on: http://localhost:5000")
    print("=" * 60)
    
    # Run the Flask app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )
