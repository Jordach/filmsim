@echo off
rem Tests, builds and zips the Windows package, see tools\release_windows.py
setlocal
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0tools\release_windows.py" %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo No release was made.
rem a double click gives no options: keep the window open
if "%~1"=="" pause
exit /b %CODE%
