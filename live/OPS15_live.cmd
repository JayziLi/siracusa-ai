@echo off
rem OPS15_live.cmd          the window; press the start button there, F8 stops
rem OPS15_live.cmd check    the offline self-check, does not touch the emulator
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
python -B scripts\ops15\live\console.py %*
