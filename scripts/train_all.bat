@echo off
rem Train PTv3 and Sonata on all datasets, one after another. Run inside the pointcept env.
cd /d D:\wfadilah01\Softwares\Pointcept
set PYTHONPATH=.
set SONATA=weight=weights/sonata/pretrain-sonata-v1m1-0-base.pth
set TAG=v1

for %%E in (ptv3-sitinggil ptv3-stras_lidar ptv3-stras_mvs) do call :run %%E
for %%E in (sonata-stras_lidar sonata-sitinggil sonata-stras_mvs) do call :run %%E "%SONATA%"
echo ===== all runs finished =====
goto :eof

:run
set EXP=semseg-%1-%TAG%
if exist exp\mydata\%EXP% (
    echo ===== skip %EXP%: exp\mydata\%EXP% already exists =====
    goto :eof
)
echo ===== %EXP% =====
python tools\train.py --config-file configs\mydata\semseg-%1.py --num-gpus 1 --options save_path=exp/mydata/%EXP% %~2
goto :eof
