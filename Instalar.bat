@echo off
setlocal
title Instalar NEU Defect Inspector
cd /d "%~dp0"
chcp 65001 >nul

if exist ".venv\listo.txt" (
    echo La app ya esta instalada. Usa Abrir_App.bat
    if not "%~1"=="auto" pause
    exit /b 0
)

set "PYCMD="
for %%V in (3.12 3.11 3.10 3.13) do (
    if not defined PYCMD (
        py -%%V -c "import sys" >nul 2>nul && set "PYCMD=py -%%V"
    )
)
if not defined PYCMD (
    python -c "import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,13))" >nul 2>nul && set "PYCMD=python"
)
if not defined PYCMD (
    echo ERROR: Se necesita Python entre 3.10 y 3.13.
    echo Descargalo en https://www.python.org/downloads/
    pause
    exit /b 1
)

echo Creando el entorno con %PYCMD%...
%PYCMD% -m venv .venv || goto :error
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip || goto :error

nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo Sin GPU NVIDIA: se instala PyTorch para CPU.
    "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :error
) else (
    echo GPU NVIDIA detectada: se instala PyTorch con CUDA. Son unos 3 GB.
    "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :error
)
"%PY%" -m pip install -r requirements.txt || goto :error

echo ok> ".venv\listo.txt"
echo.
echo Instalacion completada. Usa Abrir_App.bat para abrir la app.
if not "%~1"=="auto" pause
exit /b 0

:error
echo.
echo La instalacion fallo. Revisa el mensaje de arriba.
pause
exit /b 1
