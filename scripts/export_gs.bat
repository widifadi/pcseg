@echo off
rem Export 3DGS predictions: one merged PLY for inspection and per-class PLYs for the SAM3DGS metric. Run inside the pcseg env.
cd /d D:\wfadilah01\Softwares\pcseg
set PC=D:\wfadilah01\03_output\pointcept\mydata
set PREP=D:\wfadilah01\03_output\pcseg\preparations
set RES=D:\wfadilah01\03_output\pcseg\results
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
echo ===== all 3DGS exports finished =====
goto :eof

:run
set EXP=%PC%\semseg-%1-%TAG%\gs_%3
set ROOT=%PREP%\%2\pointcept_3dgs_%3
if not exist %EXP%\result (
    echo ===== skip %1 %3: no predictions =====
    goto :eof
)
echo ===== %1 (%3) =====
python -m pcseg.results.export_pointcept --root %ROOT% --result %EXP%\result --merge %1_%3_full.ply --out %PREP%\%2\check_prep\pred_gs_%TAG%\%3\%1
python -m pcseg.results.export_metric --dataset %2 --root %ROOT% --result %EXP%\result --out %RES%\metric_gs_%TAG%\%3\%1
goto :eof
