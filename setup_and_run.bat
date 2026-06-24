@echo off
title Fake Currency Detector - Setup and Run
color 0a

echo ===================================================
echo      FAKE CURRENCY DETECTION SYSTEM SETUP
echo ===================================================
echo.

echo [Step 1] Creating Virtual Environment...
py -m venv venv
if %errorlevel% neq 0 (
    echo.
    echo ❌ Failed to create virtual environment. 
    echo Please make sure you have installed Python from python.org and checked "Add to PATH".
    pause
    exit /b
)

echo [Step 2] Installing required libraries...
venv\Scripts\python -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo.
    echo ❌ Failed to install libraries.
    pause
    exit /b
)
echo ✅ Libraries installed successfully.
echo.

echo [Step 3] Training the AI Model...
venv\Scripts\python train_model.py
if %errorlevel% neq 0 (
    echo.
    echo ❌ Model training failed. Check train_model.py.
    pause
    exit /b
)
echo.

echo [Step 4] Launching Web Application...
echo.
echo 🌐 Open your browser and go to: http://127.0.0.1:8888
echo.
venv\Scripts\python app.py
pause
