@echo off
REM Create the `rsql` conda env and fetch what the project needs.
REM
REM Why not `conda create --clone`: on this host the clone copied ~0.1 GB/min (8.5 GB total,
REM >1 h) while dropping a pip-installed torch cost us a CUDA wheel once. A plain robocopy of
REM the env directory takes ~1 min, keeps the CUDA torch build intact, and conda still lists
REM the result (envs under the envs dir are discovered by directory).
setlocal
set CONDA_ROOT=C:\ProgramData\miniconda3
set BASE_ENV=torch121
set ENVS=%USERPROFILE%\.conda\envs
set PY=%ENVS%\rsql\python.exe

echo === 1/5 copy %BASE_ENV% -^> rsql (keeps torch 2.5.1+cu121, do NOT pip-install torch)
robocopy "%ENVS%\%BASE_ENV%" "%ENVS%\rsql" /MIR /MT:16 /NFL /NDL /NJH /NJS /NP /R:1 /W:1
if %ERRORLEVEL% GEQ 8 goto :fail
if not exist "%PY%" goto :fail

echo === 2/5 extra packages (--no-deps so pip cannot replace torch)
"%PY%" -m pip install --no-input --no-deps -i https://mirrors.aliyun.com/pypi/simple/ ^
    peft==0.21.3 bitsandbytes==0.48.2 pytest==9.2.0 sqlglot==28.10.1
if errorlevel 1 goto :fail
"%PY%" -m pip install --no-input -i https://mirrors.aliyun.com/pypi/simple/ pluggy iniconfig psutil tomli
if errorlevel 1 goto :fail

echo === 3/5 drop the unused torchvision (mismatched build breaks transformers imports)
"%PY%" -m pip uninstall -y torchvision
echo    (harmless if it was already absent)

echo === 4/5 download Qwen2.5-Coder weights from ModelScope (about 9.3 GB)
"%PY%" scripts\download_models.py --models 3b,1.5b
if errorlevel 1 goto :fail

echo === 5/5 environment self-check
"%PY%" scripts\check_env.py

echo.
echo Done. Next: scripts\smoke_all.cmd --offline
exit /b 0

:fail
echo.
echo FAILED with errorlevel %ERRORLEVEL%
exit /b 1
