@echo off
REM build.bat — static build of hy3.exe (no external MinGW DLLs needed)
REM Run from the MSYS2 UCRT64 terminal:  cd /e/colibri_H2Y/c  then  ./build.bat
REM (or double-click from a terminal that has gcc on PATH)

setlocal enabledelayedexpansion

REM --- locate gcc (use the one on PATH; if not found, try common MSYS2 spots) ---
where gcc >nul 2>nul
if errorlevel 1 (
  if exist "C:\msys64\ucrt64\bin\gcc.exe" (set "PATH=C:\msys64\ucrt64\bin;%PATH%")
  else if exist "C:\msys64\mingw64\bin\gcc.exe" (set "PATH=C:\msys64\mingw64\bin;%PATH%")
)

where gcc >nul 2>nul || (echo ERROR: gcc not found. Install MSYS2 + mingw-w64-x86_64-gcc. & exit /b 1)

gcc --version | find "gcc" >nul && echo Using: & gcc --version | findstr /R "gcc.*x86_64"

REM --- static build: OpenMP + pthread embedded ---
REM NOTE: -march=native (not x86-64-v3) so it runs on older CPUs without
REM "Illegal instruction". Override to -march=x86-64-v3 on an AVX2 box.
gcc -D_FILE_OFFSET_BITS=64 -O3 -march=native -fopenmp ^
  -static -static-libgcc -static-libstdc++ ^
  -Wl,-Bstatic -lgomp -lpthread -Wl,-Bdynamic ^
  -o hy3.exe hy3.c -lm

if errorlevel 1 (echo BUILD FAILED & exit /b 1)

echo.
echo BUILD OK: hy3.exe  (statically linked, no libgomp/libwinpthread needed)
echo Test load:
echo   SNAP=/e/colibri_H2Y/model ./hy3.exe 16 8
endlocal