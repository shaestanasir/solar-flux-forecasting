@echo off
python run_experiments.py
if errorlevel 1 (
    echo.
    echo EXPERIMENTS FAILED - read the error above.
    pause
    exit /b 1
)
python make_figures.py
pip freeze > requirements_frozen.txt
echo.
echo All done. Check the results and figures folders.
pause