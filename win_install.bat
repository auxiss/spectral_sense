@echo off
cd /d "%~dp0"

echo Installing app...


where python >nul 2>&1
if errorlevel 1 goto missing_python

python -m venv venv
if errorlevel 1 goto failed

venv\Scripts\python.exe -m pip install -r win_requirements.txt
if errorlevel 1 goto failed


echo @echo off > run.bat
echo echo Starting app... >> run.bat
echo cd /d "%~dp0" >> run.bat
echo set "QT_DEBUG_PLUGINS=1" >> run.bat
echo set "QT_QPA_PLATFORM_PLUGIN_PATH=%~dp0venv\Lib\site-packages\PyQt5\Qt5\plugins\platforms" >> run.bat
echo venv\Scripts\python.exe main.py >> run.bat


echo.
echo App installed.
echo Run run.bat to start.
pause
exit /b 0

:failed
echo Installation failed.
pause
exit /b 1

:missing_python
echo Python was not found on PATH. Install Python 3.12 and enable "Add Python to PATH".
goto failed
