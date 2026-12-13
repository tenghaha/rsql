@echo off
REM End-to-end smoke test. Everything is limited; nothing here trains for real.
REM   scripts\smoke_all.cmd            -- offline stages + GPU stages
REM   scripts\smoke_all.cmd --offline  -- skip every GPU stage
setlocal enabledelayedexpansion
set CONDA_ROOT=C:\ProgramData\miniconda3
set PYTHONIOENCODING=utf-8
chcp 65001 > nul
REM locale-independent timestamp: sanitise %TIME% (HH:MM:SS,ms)
set STAMP=%TIME: =0%
set STAMP=%STAMP::=%
set STAMP=%STAMP:,=%
set STAMP=%STAMP:.=%
set LOGDIR=outputs\smoke\%STAMP%
mkdir "%LOGDIR%" 2>nul
set GPU=1
if /I "%~1"=="--offline" set GPU=0
echo logs: %LOGDIR%   GPU stages: %GPU%
call "%CONDA_ROOT%\Scripts\activate.bat" rsql
if errorlevel 1 goto :fail

echo.
echo === S1 unit tests (offline, no gpu/net markers)
python -m pytest -m "not gpu and not net" -q > "%LOGDIR%\s1_pytest.log" 2>&1
if errorlevel 1 goto :fail
type "%LOGDIR%\s1_pytest.log" | findstr /R "passed failed error" 

echo.
echo === S2 schema artefact (2 databases)
python scripts\build_schema.py --split dev --limit 2 > "%LOGDIR%\s2_schema.log" 2>&1
if errorlevel 1 goto :fail

echo.
echo === S3 schema linking + rewound rewards (heuristic / gold)
python scripts\build_links.py --split dev --limit 5 --mode heuristic > "%LOGDIR%\s3_links_heur.log" 2>&1
if errorlevel 1 goto :fail
python scripts\build_links.py --split dev --limit 5 --mode gold > "%LOGDIR%\s3_links_gold.log" 2>&1
if errorlevel 1 goto :fail

echo.
echo === S4 mock inference + evaluation (harness only)
set SMOKERUN=outputs\runs\smoke_mock
if exist "%SMOKERUN%" rmdir /s /q "%SMOKERUN%"
python scripts\run_inference.py --config configs\infer_mock_smoke.yaml --split minidev --limit 5 --out "%SMOKERUN%" > "%LOGDIR%\s4_infer_mock.log" 2>&1
if errorlevel 1 goto :fail
python scripts\evaluate.py --config configs\eval_bird.yaml --split minidev --records "%SMOKERUN%\predictions.jsonl" > "%LOGDIR%\s4_eval.log" 2>&1
if errorlevel 1 goto :fail

echo.
echo === S5 STaR data construction (offline teacher)
python scripts\build_star_data.py --config configs\star_3b_smoke.yaml --split dev --limit 2 --teacher mock > "%LOGDIR%\s5_star.log" 2>&1
if errorlevel 1 goto :fail

echo.
echo === S6 SFT data
python scripts\build_sft_data.py --split dev --limit 4 > "%LOGDIR%\s6_sft_data.log" 2>&1
if errorlevel 1 goto :fail

if "%GPU%"=="0" (
  echo.
  echo Offline stages done ^(GPU stages skipped^).
  exit /b 0
)

echo.
echo === S7 3B 4-bit load + one generation (VRAM check)
python scripts\run_inference.py --config configs\infer_3b_smoke.yaml --split minidev --limit 1 > "%LOGDIR%\s7_infer_3b.log" 2>&1
if errorlevel 1 goto :fail

echo.
echo === S8 GRPO smoke (2 steps, G=2, answer-only prompt so rewards differentiate)
python scripts\run_grpo.py --config configs\grpo_3b_smoke.yaml --split dev --limit 2 --prompt-limit 2 ^
    --steps 2 --group-size 2 --max-new-tokens 128 ^
    --set rewards.format.require_reasoning=false --set grpo.temperature=0.8 > "%LOGDIR%\s8_grpo.log" 2>&1
if errorlevel 1 goto :fail

echo.
echo === S9 SFT smoke (2 steps)
python scripts\run_sft.py --config configs\sft_3b_smoke.yaml --split dev --limit 4 --data artifacts\sft\dev.jsonl --steps 2 > "%LOGDIR%\s9_sft.log" 2>&1
if errorlevel 1 goto :fail

echo.
echo All smoke stages passed. Logs in %LOGDIR%
exit /b 0

:fail
echo.
echo FAILED. See %LOGDIR%
exit /b 1
