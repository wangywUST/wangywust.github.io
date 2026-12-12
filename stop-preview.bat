@echo off
rem Double-click to stop the local preview server (port 4000).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop-preview.ps1" %*
if errorlevel 1 pause