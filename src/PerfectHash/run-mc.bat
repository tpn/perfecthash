@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "McDir=..\..\build\mc"
if not exist "%McDir%" mkdir "%McDir%" || exit /b 1
mc.exe -v -o -c -b -h "%McDir%" -x . -km PerfectHashEvents.man PerfectHashErrors.mc || exit /b 1
copy /Y "%McDir%\PerfectHashErrors.h" "..\..\include\PerfectHash\PerfectHashErrors.h" >nul
