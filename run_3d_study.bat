@echo off
setlocal
cd /d "%~dp0"

set "CONFIG=configs\study_organamnist_128_mobilenet.yaml"
if not "%~1"=="" (
    if exist "%~1" (
        set "CONFIG=%~1"
        shift
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [!] .venv not found. Running setup.bat first...
    call setup.bat
    if %ERRORLEVEL% neq 0 exit /b 1
)

echo [*] Step 1/2: Running FedMedAI parallel simulation (%CONFIG%)...
".venv\Scripts\python.exe" -m experiments.run_simulation --config "%CONFIG%" %*
if %ERRORLEVEL% neq 0 (
    echo [x] Simulation failed!
    pause
    exit /b 1
)

echo.
echo [*] Step 2/2: Computing 3D PCA, Ideal Goals, and rendering all 2D and 3D plots...
".venv\Scripts\python.exe" scripts\analyze_3d_study.py --config "%CONFIG%"
if %ERRORLEVEL% neq 0 (
    echo [x] 3D analysis/plotting failed!
    pause
    exit /b 1
)

echo.
echo [+] All simulations and 2D/3D plots completed!
pause
