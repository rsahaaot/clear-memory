@echo off
REM CLEAR one-click start for Windows. Run from the clear-memory folder.
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv || goto :err
  call .venv\Scripts\activate.bat
  python -m pip install -r requirements.txt || goto :err
) else (
  call .venv\Scripts\activate.bat
)
if not exist configs\local.json (
  python -m app.cli init --user %USERNAME% --admin
  echo Copy the token above; you will paste it into the web console.
  pause
)
python -m app.cli doctor
python -m app.cli serve
goto :eof
:err
echo Setup failed. Check that Python 3.10+ is installed and on PATH.
pause
