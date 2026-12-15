@echo off
rem Export predictions (test tiles + training scene) to PLY, metric PLYs and confusion matrices. Run inside the pcseg env.
cd /d D:\wfadilah01\Softwares\pcseg
set PC=D:\wfadilah01\03_output\pointcept\mydata
set PREP=D:\wfadilah01\03_output\pcseg\preparations
set RES=D:\wfadilah01\03_output\pcseg\results
set ASSESS=D:\wfadilah01\04_results\03_3DGS_PBSS-Assessments
set TAG=v2

python -m pcseg.results.extract_logs --exp_root %PC% --out %ASSESS%\summary.csv
call :run ptv3-sitinggil sitinggil_3D_2025
call :run ptv3-stras_lidar stras_3D_2022_lidar
call :run ptv3-stras_mvs stras_3D_2022_mvs
call :run sonata-sitinggil sitinggil_3D_2025
call :run sonata-stras_lidar stras_3D_2022_lidar
call :run sonata-stras_mvs stras_3D_2022_mvs
echo ===== all exports finished =====
goto :eof

:run
set EXP=%PC%\semseg-%1-%TAG%
set ROOT=%PREP%\%2\pointcept
set OUT=%PREP%\%2\check_prep\pred_%TAG%\%1
echo ===== %1 =====
python -m pcseg.results.export_pointcept --root %ROOT% --result %EXP%\result --out %OUT%\test
python -m pcseg.results.export_pointcept --root %ROOT% --result %EXP%\train_eval\result --out %OUT%\train
python -m pcseg.results.export_pointcept --root %ROOT% --result %EXP%\result %EXP%\train_eval\result --merge %1_full.ply --out %OUT%
python -m pcseg.results.export_metric --dataset %2 --result %EXP%\result %EXP%\train_eval\result --out %RES%\metric_%TAG%\%1
python -m pcseg.results.confusion --exp %EXP%
python -m pcseg.results.confusion --exp %EXP%\train_eval --split train
goto :eof
