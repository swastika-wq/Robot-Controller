$ErrorActionPreference = "Stop"

# Run from the repository root in a Visual Studio 2022/2026 x64 Developer PowerShell.
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "CMake was not found. Install CMake and add it to PATH."
}
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python was not found. Install Python 3.11 or 3.12 and add it to PATH."
}

python -c "import sys; print('Python:', sys.executable); print('Version:', sys.version)"
$pythonExe = (python -c "import sys; print(sys.executable)").Trim()
$pybindDir = (python -m pybind11 --cmakedir).Trim()
cmake -S . -B build -A x64 "-DPython_EXECUTABLE=$pythonExe" "-Dpybind11_DIR=$pybindDir"
if ($LASTEXITCODE -ne 0) { throw "CMake configuration failed." }
cmake --build build --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "C++ build failed." }
ctest --test-dir build -C Release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "C++ planner smoke test failed." }

$env:PYTHONPATH = "$((Get-Location).Path)\build\Release;$env:PYTHONPATH"
python -c "import planner; print('Native planner module loaded:', planner.__doc__)"
if ($LASTEXITCODE -ne 0) { throw "The planner extension was built but could not be imported." }
Write-Host "Build and import test passed." -ForegroundColor Green
