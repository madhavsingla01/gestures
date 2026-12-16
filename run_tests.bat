@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PY_EXE="

for %%P in (
    "%~dp0.venv\Scripts\python.exe"
    "%~dp0..\.venv\Scripts\python.exe"
    "%VIRTUAL_ENV%\Scripts\python.exe"
    "C:\Users\asus\.gemini\antigravity\scratch\teamwork\26d66c10-e743-446a-a3bb-1e70b499a969\.venv\Scripts\python.exe"
    "python"
) do (
    if not defined PY_EXE (
        set "CANDIDATE=%%~P"
        if "!CANDIDATE!"=="python" (
            where python >nul 2>&1
            if not errorlevel 1 (
                python -m pytest --version >nul 2>&1
                if not errorlevel 1 set "PY_EXE=python"
            )
        ) else (
            if exist "!CANDIDATE!" (
                "!CANDIDATE!" -m pytest --version >nul 2>&1
                if not errorlevel 1 set "PY_EXE=!CANDIDATE!"
            )
        )
    )
)

if not defined PY_EXE (
    echo [ERROR] No Python environment with pytest found.
    echo Install dev dependencies with: python -m pip install -e ".[dev]"
    exit /b 1
)

echo Using Python: %PY_EXE%
echo.
echo === Running pytest (tests/) ===
"%PY_EXE%" -m pytest tests %*
if errorlevel 1 exit /b %errorlevel%

if "%~1"=="" (
    if exist "audit\smoke_checks.py" (
        echo.
        echo === Running audit/smoke_checks.py ===
        "%PY_EXE%" audit\smoke_checks.py
        if errorlevel 1 exit /b %errorlevel%
    )
)

echo.
echo All tests passed!
exit /b 0
