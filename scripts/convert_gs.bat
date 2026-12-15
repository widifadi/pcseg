@echo off
rem Convert every configured 3DGS source to Pointcept scenes per dataset, then add PCA normals. Run inside the pcseg env.
rem Sources that are null (or absent) under gs: in configs/datasets.yaml are skipped.
cd /d D:\wfadilah01\Softwares\pcseg
set PREP=D:\wfadilah01\03_output\pcseg\preparations
set SOURCES=saga

for %%S in (%SOURCES%) do (
    for %%D in (sitinggil_3D_2025 stras_3D_2022_lidar stras_3D_2022_mvs) do call :run %%D %%S
)
echo ===== all conversions finished =====
goto :eof

:run
echo ===== %1 (%2) =====
python -m pcseg.tools.gs_to_pointcept --dataset %1 --source %2
if errorlevel 1 goto :eof
python -m pcseg.tools.add_normals --root %PREP%\%1\pointcept_3dgs_%2
goto :eof
