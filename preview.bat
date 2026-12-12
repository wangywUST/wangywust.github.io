@echo off
rem Double-click to start local preview (GitHub Pages-identical rendering).
rem Livereload ON by default: save a file, browser refreshes by itself.
rem Pure mode (no injected refresh script): powershell -File serve.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve.ps1" -Reload %*
if errorlevel 1 pause