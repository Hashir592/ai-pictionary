@echo off
rem Double-click this file to start AI Pictionary.
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto run
echo First time setup. This downloads PyTorch and takes a few minutes...
python -m venv .venv
if errorlevel 1 goto nopython
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

:run
".venv\Scripts\python.exe" app\server.py --open
pause
exit /b

:nopython
echo.
echo Python was not found. Install Python 3.10 or newer from python.org
echo and tick "Add python.exe to PATH" during installation.
pause
exit /b 1

:failed
echo.
echo Installing the libraries failed. Check your internet connection, delete the .venv folder and try again.
rmdir /s /q .venv
pause
exit /b 1
