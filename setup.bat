@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "HF_HOME=%~dp0models\hf_cache"
set "HUGGINGFACE_HUB_CACHE=%~dp0models\hf_cache\hub"
set "PYTHONUTF8=1"

echo [1/5] Python仮想環境 (.venv) を確認/作成しています...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 1

echo [2/5] PyTorch (CUDA 12.8) と Irodori-TTS 依存パッケージを導入しています...
".venv\Scripts\pip.exe" install "torch>=2.10.0,<2.11.0" "torchaudio>=2.10.0,<2.11.0" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 exit /b 1

if not exist "vendor\Irodori-TTS\.git" (
    git clone https://github.com/Aratako/Irodori-TTS.git vendor\Irodori-TTS
    if errorlevel 1 exit /b 1
)
".venv\Scripts\pip.exe" install -r requirements.txt "dacvae @ git+https://github.com/facebookresearch/dacvae" "silentcipher @ git+https://github.com/SesameAILabs/silentcipher.git@d46d7d0893a583d8968ab3a6626e2289faec9152" "transformers>=5.12.1,<6" "safetensors>=0.7.0" "sentencepiece>=0.1.99" "peft>=0.18.0" "pyyaml>=6.0" "numba>=0.57.0" "llvmlite>=0.40.0" "tqdm>=4.67.3" "torchcodec>=0.10.0,<0.11.0"
if errorlevel 1 exit /b 1
".venv\Scripts\pip.exe" install --no-deps -e vendor\Irodori-TTS
if errorlevel 1 exit /b 1

echo [3/5] speech.cpp (srefブランチ) のソースとビルドを確認しています...
if not exist "vendor\speech.cpp\.git" (
    git clone --branch sref --recurse-submodules https://github.com/p1atdev/speech.cpp.git vendor\speech.cpp
    if errorlevel 1 exit /b 1
)
if not exist "bin\speech.exe" (
    if exist "vendor\build_speech_vulkan.bat" (
        call "vendor\build_speech_vulkan.bat"
        if not errorlevel 1 (
            if exist "vendor\speech.cpp\build-vulkan\speech.exe" copy /y "vendor\speech.cpp\build-vulkan\speech.exe" "bin\" >nul
        )
    )
)

echo [4/5] モデル重みファイルを %~dp0models\ へダウンロードしています...
".venv\Scripts\python.exe" -c "import os; os.environ['HF_HOME']=r'%~dp0models\hf_cache'; os.environ['HUGGINGFACE_HUB_CACHE']=r'%~dp0models\hf_cache\hub'; from huggingface_hub import hf_hub_download, snapshot_download; import sys; sys.path.insert(0, r'%~dp0vendor\Irodori-TTS'); from irodori_tts.inference_runtime import download_hf_checkpoint; print('v5:', download_hf_checkpoint('Aratako/Irodori-TTS-v5-Small')); print('dacvae:', snapshot_download('Aratako/Semantic-DACVAE-Japanese-32dim')); print('silentcipher:', snapshot_download('sony/silentcipher')); print('gguf-v4.1:', hf_hub_download('p1atdev/Irodori-TTS-v4.1-Small-Sref-GGUF', 'Irodori-TTS-884M-sref-v4.1-Q8_0.gguf', local_dir=r'%~dp0models\gguf')); print('gguf-v5:', hf_hub_download('p1atdev/Irodori-TTS-v5-Small-Sref-GGUF', 'Irodori-TTS-1.3B-sref-v5-Q8_0.gguf', local_dir=r'%~dp0models\gguf'))"
if errorlevel 1 exit /b 1

echo [5/5] セットアップが完了しました。start.bat で起動できます。
pause
