@echo off
setlocal
title AI Batch Compressor

:: Move to the directory where the script is located
cd /d "%~dp0"

echo [~] Starting AI Batch Compressor...

:: Check if the CUDA environment exists
if exist "venv_cuda\Scripts\python.exe" (
    echo [+] Using GPU-optimized environment (venv_cuda)
    "venv_cuda\Scripts\python.exe" "app.py"
) else (
    echo [!] venv_cuda not found. Using system python...
    python "app.py"
)

:: If there was an error, keep the window open
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [!] The application stopped with error code %ERRORLEVEL%
    pause
)

:: Always pause at the end for the user to see diagnostics
echo.
echo Launching process finished.
pause