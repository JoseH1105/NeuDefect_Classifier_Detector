@echo off
title NEU Defect Inspector
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"

if not exist ".venv\listo.txt" (
    echo Primera vez: se instalaran las dependencias. Puede tardar varios minutos.
    call "%~dp0Instalar.bat" auto || exit /b 1
)

rem Si la app ya esta abierta, solo abre el navegador
netstat -ano | findstr /c:":7860 " | findstr /c:"LISTENING" >nul
if not errorlevel 1 (
    start "" "http://localhost:7860"
    exit /b 0
)

echo Iniciando la app. El navegador se abrira solo en unos segundos.
echo Para cerrarla, cierra esta ventana.
echo.
".venv\Scripts\python.exe" app.py
if errorlevel 1 (
    echo.
    echo La app se cerro con un error. Revisa el mensaje de arriba.
)
pause
