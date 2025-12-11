@echo off
REM Run FocusCam using the Python 3.10 virtual environment
echo Checking Python 3.10 environment...

if not exist venv310\Scripts\python.exe (
    echo Creating virtual environment...
    py -3.10 -m venv venv310
)

if not exist venv310\Scripts\streamlit.exe (
    echo Installing dependencies - this may take a few minutes...
    venv310\Scripts\python -m pip install -r requirements.txt
)

echo Starting FocusCam...
venv310\Scripts\streamlit run focuscam/app.py
pause
