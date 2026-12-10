@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "HF_HOME=%~dp0models\hf_cache"
set "HUGGINGFACE_HUB_CACHE=%~dp0models\hf_cache\hub"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python仮想環境 .venv が見つかりません。
    echo 先に setup.bat を実行して環境構築を行ってください。
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m app.main
set "APP_EXIT=%ERRORLEVEL%"
if "%APP_EXIT%"=="2" (
    echo.
    echo [INFO] すでに起動中のインスタンスがあります。上の URL をブラウザで開いてください。
    pause
    exit /b 0
)
if not "%APP_EXIT%"=="0" (
    echo.
    echo [ERROR] サーバーが異常終了しました。
    pause
    exit /b %APP_EXIT%
)
