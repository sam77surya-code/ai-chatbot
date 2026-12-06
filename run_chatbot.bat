@echo off
setlocal
cd /d "%~dp0"
title NovaCart AI Customer Support Chatbot

if not exist ".venv\Scripts\python.exe" (
    echo [Setup] Creating virtual environment and installing dependencies...
    where py >nul 2>&1 && (py -m venv .venv) || (python -m venv .venv)
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

echo ============================================================
echo   NovaCart AI Customer Support Chatbot
echo   Web UI  : http://127.0.0.1:8001
echo   API Docs: http://127.0.0.1:8001/docs
echo   Press Ctrl+C to stop the server.
echo ============================================================

start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 40;$i++){try{Invoke-RestMethod 'http://127.0.0.1:8001/health' -TimeoutSec 1|Out-Null; Start-Process 'http://127.0.0.1:8001'; break}catch{Start-Sleep -Milliseconds 500}}"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8001
pause
