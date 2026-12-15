@echo off
rem Inference on the converted 3DGS scenes with the last checkpoint. Run inside the pointcept env.
cd /d D:\wfadilah01\Softwares\Pointcept
set PYTHONPATH=.
set PREP=D:\wfadilah01\03_output\pcseg\preparations
set TAG=v2
set SOURCES=saga

for %%S in (%SOURCES%) do (
    call :run ptv3-sitinggil sitinggil_3D_2025 %%S
    call :run ptv3-stras_lidar stras_3D_2022_lidar %%S
    call :run ptv3-stras_mvs stras_3D_2022_mvs %%S
    call :run sonata-sitinggil sitinggil_3D_2025 %%S
    call :run sonata-stras_lidar stras_3D_2022_lidar %%S
    call :run sonata-stras_mvs stras_3D_2022_mvs %%S
)
echo ===== all 3DGS inference finished =====
goto :eof

:run
set EXP=D:\wfadilah01\03_output\pointcept\mydata\semseg-%1-%TAG%
set GS=%PREP%\%2\pointcept_3dgs_%3
if not exist %GS% (
    echo ===== skip %1 %3: no %GS% =====
    goto :eof
)
if exist %EXP%\gs_%3\result\*_pred.npy (
    echo ===== skip %1 %3: already done =====
    goto :eof
)
echo ===== %1 on 3DGS %3 =====
python tools\test.py --config-file configs\mydata\semseg-%1.py --num-gpus 1 --options save_path=%EXP%\gs_%3 weight=%EXP%\model\model_last.pth data.test.data_root=%GS%
goto :eof
