@echo off
title Fake Currency Tools Menu
color 0b
cls

:MENU
echo ===================================================
echo     FAKE CURRENCY PROJECT TOOLS
echo ===================================================
echo.
echo  [1] Train Model (train_model.py)
echo  [2] Create Dataset from Images (create_dataset_from_images.py)
echo  [3] Run Preprocessing Demo (preprocessing_demo.py)
echo  [4] Run Web App (app.py)
echo  [5] Exit
echo.
echo ===================================================
set /p option="Select an option (1-5): "

if "%option%"=="1" goto TRAIN
if "%option%"=="2" goto DATASET
if "%option%"=="3" goto DEMO
if "%option%"=="4" goto APP
if "%option%"=="5" exit

echo.
echo ❌ Invalid option. Try again.
echo.
pause
cls
goto MENU

:TRAIN
cls
echo 🚀 Running Training Script...
venv\Scripts\python.exe train_model.py
echo.
pause
cls
goto MENU

:DATASET
cls
echo 📸 Running Dataset Creator...
venv\Scripts\python.exe create_dataset_from_images.py
echo.
pause
cls
goto MENU

:DEMO
cls
echo 🖼 Running Preprocessing Demo...
venv\Scripts\python.exe preprocessing_demo.py
echo.
pause
cls
goto MENU

:APP
cls
echo 🌐 Launching Web App...
venv\Scripts\python.exe app.py
echo.
pause
cls
goto MENU
