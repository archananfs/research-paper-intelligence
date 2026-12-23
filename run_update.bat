@echo off

REM Navigate to project directory
cd /d "%~dp0"

REM Create logs directory
if not exist logs mkdir logs

REM Record execution start
echo =========================================== >> logs\update.log
echo Update started: %date% %time% >> logs\update.log

REM Run update pipeline using virtual environment
".venv\Scripts\python.exe" -u -m src.pipeline.update_pipeline >> logs\update.log 2>&1

REM Capture execution status
set "RESULT=%ERRORLEVEL%"

REM Record execution result
if %RESULT% EQU 0 (
    echo Update completed successfully. >> logs\update.log
) else (
    echo Update failed with error %RESULT%. >> logs\update.log
)

echo Update finished: %date% %time% >> logs\update.log
echo =========================================== >> logs\update.log

exit /b %RESULT%