@echo off
cd /d "%~dp0"

echo Installing app...

echo Choose the Spectral Sense front end to install:
echo   d) Desktop
echo   w) Web
echo   b) Both
set /p INSTALL_CHOICE=Selection [d/w/b]:

if /I "%INSTALL_CHOICE%"=="d" goto install_desktop
if /I "%INSTALL_CHOICE%"=="w" goto install_web
if /I "%INSTALL_CHOICE%"=="b" goto install_both
echo Invalid selection.
goto failed

:install_desktop
set "INSTALL_MODE=desktop"
set "INSTALL_EXTRA=desktop"
goto install

:install_web
set "INSTALL_MODE=web"
set "INSTALL_EXTRA=web"
goto install

:install_both
set "INSTALL_MODE=both"
set "INSTALL_EXTRA=desktop,web"
goto install

:install
where python >nul 2>&1
if errorlevel 1 goto missing_python

python -m venv venv
if errorlevel 1 goto failed

echo Checking for NVIDIA hardware...
powershell -NoProfile -Command "try { if (Get-CimInstance Win32_VideoController -ErrorAction Stop | Where-Object { $_.PNPDeviceID -match 'VEN_10DE' }) { exit 0 } } catch {}; exit 1"
if errorlevel 1 goto install_cpu_torch
echo NVIDIA hardware detected; installing the standard PyTorch package.
goto install_project

:install_cpu_torch
echo No NVIDIA hardware detected; installing CPU-only PyTorch.
venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu --upgrade --force-reinstall "torch>=2.0"
if errorlevel 1 goto failed

:install_project
venv\Scripts\python.exe -m pip install ".[%INSTALL_EXTRA%]"
if errorlevel 1 goto failed

(
echo @echo off
echo cd /d "%%~dp0"
echo set "INSTALL_MODE=%INSTALL_MODE%"
echo if /I "%%INSTALL_MODE%%"=="both" set /p INSTALL_MODE=Start desktop or web?
echo if /I "%%INSTALL_MODE%%"=="desktop" goto launch_desktop
echo if /I "%%INSTALL_MODE%%"=="web" goto launch_web
echo echo Invalid selection.
echo exit /b 1
echo :launch_desktop
echo set "QT_DEBUG_PLUGINS=1"
echo set "QT_QPA_PLATFORM_PLUGIN_PATH=%%~dp0venv\Lib\site-packages\PyQt5\Qt5\plugins\platforms"
echo venv\Scripts\spectral-sense-desktop.exe
echo exit /b %%ERRORLEVEL%%
echo :launch_web
echo venv\Scripts\spectral-sense-web.exe
echo exit /b %%ERRORLEVEL%%
) > run.bat


echo.
echo App installed.
echo Run run.bat to launch the selected front end.
pause
exit /b 0

:failed
echo Installation failed.
pause
exit /b 1

:missing_python
echo Python was not found on PATH. Install Python 3.12 and enable "Add Python to PATH".
goto failed
