@echo off
cd /d "%~dp0"

py -3.12 -m venv venv
if errorlevel 1 goto failed

venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo @echo off > run.bat
echo cd /d "%%~dp0" >> run.bat
echo venv\Scripts\python.exe main.py >> run.bat

echo.
echo App installed.
echo Run run.bat to start.
pause
exit /b 0

:failed
echo Installation failed. Make sure Python 3.12 and the "py" launcher are installed.
pause
exit /b 1
