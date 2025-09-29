#!/usr/bin/env python3
"""
Frontend Launcher for Crop Yield Prediction System
=================================================
Simple script to start the web frontend with proper setup and validation.
"""

import os
import sys
import subprocess
import webbrowser
import time
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = ['flask', 'flask_cors', 'pandas']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\nInstall missing packages with:")
        print(f"   pip install {' '.join(missing_packages)}")
        return False
    
    return True

def check_model_artifacts():
    """Check if model artifacts are available"""
    model_dir = Path("models")
    required_files = [
        "best_model.pkl",
        "scaler.pkl", 
        "label_encoder.pkl",
        "feature_info.pkl",
        "training_metadata.pkl"
    ]
    
    if not model_dir.exists():
        print("⚠️ Models directory not found")
        print("   Run 'python main_pipeline.py' first to train the model")
        return False
    
    missing_files = []
    for file in required_files:
        if not (model_dir / file).exists():
            missing_files.append(file)
    
    if missing_files:
        print("⚠️ Missing model artifacts:")
        for file in missing_files:
            print(f"   - models/{file}")
        print("   Run 'python main_pipeline.py' to generate missing files")
        return False
    
    return True

def start_frontend_server():
    """Start the Flask frontend server"""
    frontend_dir = Path("frontend")
    
    if not frontend_dir.exists():
        print("❌ Frontend directory not found")
        return False
    
    backend_file = frontend_dir / "backend.py"
    if not backend_file.exists():
        print("❌ Backend file not found at frontend/backend.py")
        return False
    
    print("🚀 Starting frontend server...")
    print("   Server will be available at: http://localhost:5000")
    print("   Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        # Change to frontend directory and start server
        os.chdir(frontend_dir)
        
        # Start the Flask server
        subprocess.run([sys.executable, "backend.py"], check=True)
        
    except KeyboardInterrupt:
        print("\n✅ Server stopped by user")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Server failed to start: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def open_browser():
    """Open the frontend in the default browser"""
    try:
        # Wait a moment for server to start
        time.sleep(2)
        webbrowser.open("http://localhost:5000")
        print("🌐 Opening browser...")
    except Exception as e:
        print(f"⚠️ Could not open browser automatically: {e}")
        print("   Please open http://localhost:5000 manually")

def main():
    """Main launcher function"""
    print("=" * 60)
    print("🌾 CROP YIELD PREDICTION - FRONTEND LAUNCHER")
    print("=" * 60)
    
    # Check current directory
    if not Path("prediction_service.py").exists():
        print("❌ Please run this script from the project root directory")
        print("   (The directory containing prediction_service.py)")
        sys.exit(1)
    
    # Check dependencies
    print("📦 Checking dependencies...")
    if not check_dependencies():
        sys.exit(1)
    print("✅ All dependencies available")
    
    # Check model artifacts
    print("🤖 Checking model artifacts...")
    model_available = check_model_artifacts()
    if model_available:
        print("✅ Model artifacts found")
    else:
        print("⚠️ Model artifacts missing - frontend will use simulation mode")
    
    # Check frontend files
    print("🎨 Checking frontend files...")
    frontend_files = [
        "frontend/index.html",
        "frontend/styles.css", 
        "frontend/script.js",
        "frontend/backend.py"
    ]
    
    missing_frontend = []
    for file in frontend_files:
        if not Path(file).exists():
            missing_frontend.append(file)
    
    if missing_frontend:
        print("❌ Missing frontend files:")
        for file in missing_frontend:
            print(f"   - {file}")
        sys.exit(1)
    
    print("✅ Frontend files found")
    
    print("\n" + "=" * 60)
    print("🚀 STARTING FRONTEND SERVER")
    print("=" * 60)
    
    # Start server in a separate thread and open browser
    import threading
    browser_thread = threading.Thread(target=open_browser)
    browser_thread.daemon = True
    browser_thread.start()
    
    # Start the frontend server
    success = start_frontend_server()
    
    if success:
        print("\n✅ Frontend session completed successfully")
    else:
        print("\n❌ Frontend session ended with errors")
        sys.exit(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✅ Launcher stopped by user")
    except Exception as e:
        print(f"\n❌ Launcher failed: {e}")
        sys.exit(1)
