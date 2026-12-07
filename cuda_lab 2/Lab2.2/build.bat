@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
  echo vcvars not found, trying vcvarsall
  call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
)
nvcc -O2 -lineinfo -std=c++17 -Xcompiler /Zc:preprocessor dot_rows_shared.cu -o dot_rows_shared.exe
if errorlevel 1 exit /b 1
nvcc -O2 -lineinfo -std=c++17 -Xcompiler /Zc:preprocessor dot_rows_coop.cu -o dot_rows_coop.exe
if errorlevel 1 exit /b 1
echo BUILD OK