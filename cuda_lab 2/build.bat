@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc -O2 -lineinfo dot_rows_slow.cu   -o dot_rows_slow.exe
nvcc -O2 -lineinfo dot_rows_shared.cu -o dot_rows_shared.exe
