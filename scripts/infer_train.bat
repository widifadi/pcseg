@echo off
rem Inference on the training scene with the last checkpoint. Run inside the pointcept env.
cd /d D:\wfadilah01\Softwares\Pointcept
set PYTHONPATH=.
set TAG=v2
set OUT=D:\wfadilah01\03_output\pointcept\mydata

for %%E in (ptv3-sitinggil ptv3-stras_lidar ptv3-stras_mvs sonata-sitinggil sonata-stras_lidar sonata-stras_mvs) do call :run %%E
echo ===== all inference finished =====
goto :eof

:run
set EXP=%OUT%\semseg-%1-%TAG%
if exist %EXP%\train_eval\result\*_pred.npy (
    echo ===== skip %EXP%: train_eval already done =====
    goto :eof
)
echo ===== %EXP% =====
python tools\test.py --config-file configs\mydata\semseg-%1.py --num-gpus 1 --options save_path=%EXP%\train_eval weight=%EXP%\model\model_last.pth data.test.split=train
goto :eof