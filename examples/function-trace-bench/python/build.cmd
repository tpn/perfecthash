@echo off
rem Copyright (c) 2026 PerfectHash contributors
rem SPDX-License-Identifier: Apache-2.0
rem Run from an isolated CPython 3.12 source root in a VS x64 tools shell.
setlocal
set "flags=/p:Platform=x64 /p:Configuration=Release /p:KillPython=false /p:PythonForBuild=python"
set "out=PCbuild\amd64"
cl /nologo /c /MD /O2 "%~dp0exports.cpp" || exit /b 1
ml64 /nologo /c "%~dp0..\penter_x64.asm" || exit /b 1
msbuild PCbuild\_freeze_module.vcxproj %flags% || exit /b 1
msbuild PCbuild\pythoncore.vcxproj %flags% /p:IncludeExternals=true ^
    "/p:ForceImportBeforeCppTargets=%~dp0Trace.targets" %* || exit /b 1
cl /nologo /std:c++17 /I PC /I Include /MD /EHsc /FAs /O2 "%~dp0capture.cpp" ^
    /link /LIBPATH:%out% /STACK:2000000 /OUT:%out%\capture.exe || exit /b 1
