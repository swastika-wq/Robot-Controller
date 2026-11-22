# Windows setup and first tests

## Safety first

Motor output is disabled unless `ROBOT_ENABLE_MOTORS=1` is explicitly set. Keep it disabled during installation, camera calibration, localization tests, and planner tests. Before any physical movement, lift the robot so its wheels cannot touch the floor, verify the emergency stop, and confirm the firmware's neutral PWM value is 90.

## 1. Install tools

- Windows 10/11 x64
- Visual Studio Build Tools or Visual Studio with **Desktop development with C++** and the Windows SDK
- CMake 3.18 or newer
- Python 3.11 or 3.12 x64

Use a Visual Studio x64 Developer PowerShell so MSVC and the Windows SDK are on PATH.

## 2. Create the Python environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements-windows.txt
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 3. Build the C++/Python extension

From the repository root:

```powershell
.\build_windows.ps1
```

This builds `build\planner*.pyd` and checks that Python can import it.

## 4. Test imports without opening a camera or moving a robot

```powershell
python -c "import constants, mainHelper, controller_main, cv_fiducial, cv_main, mainProgram; print('Python imports OK')"
```

Importing `mainProgram` must not start the camera or send commands.

## 5. Configure fiducial IDs and robot dimensions

The current uploaded configuration is not internally valid for localization: it lists only two sandbox corner IDs (`[0, 2]`), while the homography requires all four corners, and it assigns marker ID `3` to both the robot and the goal. The program now stops with a clear configuration error instead of hanging or planning toward the robot itself.

The original PARROT repository's reference layout uses these marker groups: corners `[1, 4, 7, 10]`, pallets `[2, 6, 8, 12]`, robots `[0, 3, 5]`, and goals `[9, 11, 15, 13, 14]`. The included `field1080p.jpg` also detects corner IDs `1, 4, 7, 10`. These values are only correct if your physical field uses the original marker set.

For the original layout, set these in the same PowerShell session before running the program:

```powershell
$env:ROBOT_CORNER_FIDUCIALS = "1,4,7,10"
$env:ROBOT_PALLET_FIDUCIALS = "2,6,8,12"
$env:ROBOT_FIDUCIALS = "0,3,5"
$env:ROBOT_GOAL_FIDUCIALS = "9,11,15,13,14"
$env:ROBOT_HARDWARE_NUMBERS = "3,1,2"
$env:ROBOT_FIDUCIAL_WIDTH_MM = "30"
$env:ROBOT_WHEEL_BASE_MM = "100"
$env:ROBOT_WHEEL_RADIUS_MM = "30"
```

If your setup uses one robot or different marker IDs, enter the IDs actually printed on your four field-corner markers, pallets, robot, and goal. Every physical marker must have one role only. `ROBOT_HARDWARE_NUMBERS` must be in the same order as `ROBOT_FIDUCIALS`. The marker width, wheelbase, and wheel radius must be measured from your actual hardware; do not copy reference dimensions without checking.

Reference: [original PARROT constants.py](https://github.com/PARROT-Capstone/Robot-Controller/blob/main/constants.py).

## 6. Test the camera

Set the correct camera index (the original project default is 1):

```powershell
$env:ROBOT_CAMERA_INDEX = "1"
python test_cv.py
```

Stop with Ctrl+C. If the wrong camera opens, try indices 0, 1, 2, etc. The camera intrinsics in `constants.py` are inherited from the original project and must be calibrated for the actual camera, resolution, lens, and mounting position.

## 7. Configure the robot HTTP endpoint

The original project used `http://parrot-robot{hardware_number}.wifi.local.cmu.edu`. This remains the default. If your robot is on a different network, set the template, for example:

```powershell
$env:ROBOT_3_URL = "http://192.168.4.23"
```

Set one `ROBOT_<hardware_number>_URL` variable per robot when DHCP/static IPs do not follow a predictable pattern. The original project default is the CMU robot hostname.

I checked the matching PARROT firmware source: its HTTP handler accepts `dtype=speed` with `servo1`/`servo2`, and `dtype=pallet` with `power`. Its drivetrain defines PWM 90 as neutral and has a 1,000 ms command timeout; the firmware loop calls the timeout task. This protection applies only if the robot is actually running that firmware revision. See the [HTTP handler](https://github.com/PARROT-Capstone/Robot-Firmware/blob/main/server.cpp), [drivetrain timeout](https://github.com/PARROT-Capstone/Robot-Firmware/blob/main/drivetrain.cpp), and [firmware loop](https://github.com/PARROT-Capstone/Robot-Firmware/blob/main/Robot-Firmware.ino).

The reference firmware also hardcodes the Wi-Fi SSID as `CMU-DEVICE` with a blank password. If your network differs, update those credentials in `server.cpp` and reflash the ESP8266 firmware. Do not assume the example IP range is correct; use the address assigned by your robot's network.

## 8. Hardware operation

Do not enable motor output until all of the following are confirmed:

- Correct robot fiducial IDs and hardware-number mapping in `constants.py`
- Correct camera index, camera calibration, sandbox dimensions, and marker IDs
- Robot endpoint reachable and firmware command format confirmed
- Wheels lifted for the first motor test
- Physical emergency stop reachable
- PWM neutral value and motor directions verified

Only then, in a dedicated PowerShell session, set:

```powershell
$env:ROBOT_ENABLE_MOTORS = "1"
python mainProgram.py
```

The controller is inherited research code, not safety-certified. Maintain a physical emergency stop and a clear test area. The reference firmware watchdog is a backup, not a substitute for an emergency stop, and cannot be assumed if your robot runs modified firmware.
