from copy import copy
import numpy as np
import time
import math
import requests
import mainHelper
import constants
import os
import matplotlib.pyplot as plt
from scipy import interpolate


Kpx = constants.CONTROLS_ROBOT_PID_KPx
Kdx = constants.CONTROLS_ROBOT_PID_KDx

Kpy = constants.CONTROLS_ROBOT_PID_KPy
Kdy = constants.CONTROLS_ROBOT_PID_KDy

Kpth = constants.CONTROLS_ROBOT_PID_KPtheta
Ki = constants.CONTROLS_ROBOT_PID_KItheta
Kd = constants.CONTROLS_ROBOT_PID_KDtheta

# emulate enums
xIndex = 0
yIndex = 1
thetaIndex = 2
timeIndex = 3
tagIndex = 4

dt = 1e-6

_http_session = requests.Session()


def derivative(func, x, n=1, dx=dt):
    """Numerical derivative compatible with the former scipy.misc.derivative calls."""
    if n == 1:
        return (func(x + dx) - func(x - dx)) / (2.0 * dx)
    if n == 2:
        return (func(x + dx) - 2.0 * func(x) + func(x - dx)) / (dx * dx)
    raise ValueError("Only first and second derivatives are supported")


# Based on Mobile Robot Programming Lab (CMU course) and https://www.researchgate.net/profile/Muhammad-Asif-62/publication/266798448_20140930101805712/links/543cc55d0cf24ef33b7639cb/20140930101805712.pdf

class Controller:
    def __init__(self, robotId, robotPath, forward=True):
        self.startTime = time.time()
        self.robotId = robotId
        # path is (x, y, theta, relative_time, tag)
        self.robotPath = robotPath
        if (self.robotPath is None or len(self.robotPath) < 2):
            print("Robot Path: ", self.robotPath)
            self.robotPath = None
        self.forward = forward
        self.robotError = (0, 0, 0)
        self.finishedController = False
        self.errorDiff_robot = (0, 0, 0)
        self.robotErrorLast = (0, 0, 0)
        self.robotErrorSum = (0, 0, 0)
        self.robotCommand = (0, 0)
        self.last_position_time = self.startTime
        self.state = constants.CONTROLS_STATE_DRIVING_TO_PALLET
        self.emEnableTime = None
        self.emDisableTime = None
        if self.robotPath is not None:
            enable = list(filter(lambda point: point[tagIndex] == constants.ELECTROMAGNET_ENABLE, self.robotPath))
            disable = list(filter(lambda point: point[tagIndex] == constants.ELECTROMAGNET_DISABLE, self.robotPath))
            print("Pick up points:", enable)
            if len(enable) > 0:
                self.emEnableTime = enable[0][timeIndex]
            if len(disable) > 0:
                self.emDisableTime = disable[0][timeIndex]
        if self.emEnableTime is None:
            print("PICKUP TIME NOT FOUND")
        if self.emDisableTime is None:
            print("DROPOFF TIME NOT FOUND")
        if constants.CONTROLS_DEBUG:
            self.xErrorList = []
            self.yErrorList = []
            self.timeList = []
            self.fig = plt.figure()

    def controller_getRobotVelocities(self, robotPose_global):
        global Kpx, Kdx, Kpy, Kdy, Kpth, Ki, Kd
        if self.robotPath is None:
            self.finishedController = True
            return ((0, 0, constants.ELECTROMAGNET_DONT_SEND), robotPose_global, (0, 0), (0, 0))
        # Get robot time
        currentTime = time.time()
        relativeTime = currentTime - self.startTime
        robotPose_global = list(robotPose_global)
        robotPose_global[yIndex] *= -1

        # Get past and next point
        pastPoint, nextPoint = self.controller_getPastNextPoints(relativeTime)

        # Check if going backwards - only first point should go backwards
        if (self.forward == False):
            robotPose_global[thetaIndex] += math.pi
            robotPose_global[thetaIndex] = np.arctan2(math.sin(robotPose_global[thetaIndex]), math.cos(robotPose_global[thetaIndex]))

        # Interpolate between past and next points
        xFunc, yFunc, thetaFunc = self.controller_getInterpolation(pastPoint, nextPoint)

        # Find next point in sequence in global coordinates
        targetPose_global, dxdt, dydt = self.controller_getNextTargetPoint(relativeTime, pastPoint, nextPoint, xFunc, yFunc, thetaFunc)

        # Find error in robot coordinates
        self.robotError = self.controller_getErrorRobotCoords(targetPose_global, robotPose_global)

        # Matplotlib live plot of error
        if constants.CONTROLS_DEBUG:
            self.xErrorList.append(self.robotError[xIndex])
            self.yErrorList.append(self.robotError[yIndex])
            self.timeList.append(relativeTime)

            bufferLen = 10

            while len(self.xErrorList) > bufferLen:
                self.xErrorList.pop(0)
            while len(self.yErrorList) > bufferLen:
                self.yErrorList.pop(0)
            while len(self.timeList) > bufferLen:
                self.timeList.pop(0)

            self.fig.clear()
            plt.plot(self.timeList, self.xErrorList, 'r', linestyle='-', label='xError')
            plt.show(block=False)
            plt.pause(0.0001)

        targetPose_global = (targetPose_global[xIndex], abs(targetPose_global[yIndex]), targetPose_global[thetaIndex])

        # Find error sum and error difference
        self.robotErrorSum = tuple(np.add(self.robotError, self.robotErrorSum))
        self.errorDiff_robot = tuple(np.subtract(self.robotError, self.robotErrorLast))

        # Find Feedforward term
        feedforward = self.controller_getFeedforwardTerm(relativeTime, xFunc, yFunc, thetaFunc, dxdt, dydt)

        # Find Feedback term
        if (nextPoint[tagIndex] == constants.ELECTROMAGNET_ENABLE):
            Kpx = constants.CONTROLS_PICKUP_ROBOT_PID_KPx
            Kdx = constants.CONTROLS_PICKUP_ROBOT_PID_KDx

            Kpy = constants.CONTROLS_PICKUP_ROBOT_PID_KPy
            Kdy = constants.CONTROLS_PICKUP_ROBOT_PID_KDy

            Kpth = constants.CONTROLS_PICKUP_ROBOT_PID_KPtheta
            Ki = constants.CONTROLS_PICKUP_ROBOT_PID_KItheta
            Kd = constants.CONTROLS_PICKUP_ROBOT_PID_KDtheta
        else:
            Kpx = constants.CONTROLS_ROBOT_PID_KPx
            Kdx = constants.CONTROLS_ROBOT_PID_KDx

            Kpy = constants.CONTROLS_ROBOT_PID_KPy
            Kdy = constants.CONTROLS_ROBOT_PID_KDy

            Kpth = constants.CONTROLS_ROBOT_PID_KPtheta
            Ki = constants.CONTROLS_ROBOT_PID_KItheta
            Kd = constants.CONTROLS_ROBOT_PID_KDtheta
        feedback = self.controller_getFeedbackTerm()

        # Update error last
        self.last_position_time = currentTime
        self.robotErrorLast = self.robotError

        # Return wheel speeds based on FFW + FBK terms
        self.robotCommand = tuple(np.add(feedforward, feedback))
        velLeft, velRight = self.controller_getWheelVelocities()

        # Determine when to send electromagnet command
        electromagnet_command = constants.ELECTROMAGNET_DONT_SEND

        if (self.emDisableTime is not None) and (self.emDisableTime <= relativeTime + constants.CONTROLS_ELECTROMAGNET_TIME_THRESHOLD):
            electromagnet_command = constants.ELECTROMAGNET_DISABLE
            self.finishedController = True
        elif (self.emEnableTime is not None) and (not self.finishedController) and (self.emEnableTime <= relativeTime + constants.CONTROLS_ELECTROMAGNET_TIME_THRESHOLD):
            electromagnet_command = constants.ELECTROMAGNET_ENABLE

        # Mark finished once the trajectory end time is reached (even when no electromagnet tags exist)
        if relativeTime >= self.robotPath[-1][timeIndex]:
            self.finishedController = True

        return ((velLeft, velRight, electromagnet_command), targetPose_global, feedforward, feedback)

    def controller_getPastNextPoints(self, relativeTime):
        # point is (x, y, theta, relative_time, tag)
        pastPoint = None
        nextPoint = None
        for point in self.robotPath:
            pointTime = point[timeIndex]
            if pointTime <= relativeTime:
                pastPoint = point
            if pointTime > relativeTime:
                nextPoint = point
                break

        if (pastPoint is None):
            pastPoint = nextPoint
        elif (nextPoint is None):
            nextPoint = pastPoint
        if (pastPoint is None or nextPoint is None):
            raise Exception("Error finding next point on trajectory")
        pastPointCopy = list(copy(pastPoint))
        pastPointCopy[yIndex] *= -1
        nextPointCopy = list(copy(nextPoint))
        nextPointCopy[yIndex] *= -1
        return (pastPointCopy, nextPointCopy)

    def controller_getInterpolation(self, pastPoint, nextPoint):
        if pastPoint[timeIndex] == nextPoint[timeIndex]:
            xFunc = lambda t: pastPoint[xIndex]
            yFunc = lambda t: pastPoint[yIndex]
            thetaFunc = None
        # if Thetas are same, drive straight
        elif pastPoint[thetaIndex] == nextPoint[thetaIndex]:
            deltaX = nextPoint[xIndex] - pastPoint[xIndex]
            deltaY = nextPoint[yIndex] - pastPoint[yIndex]
            deltaT = nextPoint[timeIndex] - pastPoint[timeIndex]
            xFunc = lambda t: pastPoint[xIndex] + (t - pastPoint[timeIndex]) * deltaX / deltaT
            yFunc = lambda t: pastPoint[yIndex] + (t - pastPoint[timeIndex]) * deltaY / deltaT
            thetaFunc = None
        elif pastPoint[xIndex] == nextPoint[xIndex] and pastPoint[yIndex] == nextPoint[yIndex]:
            xFunc = lambda t: pastPoint[xIndex]
            yFunc = lambda t: pastPoint[yIndex]
            thetaFunc = lambda t: ((nextPoint[thetaIndex] - pastPoint[thetaIndex]) * ((t - pastPoint[timeIndex]) / (nextPoint[timeIndex] - pastPoint[timeIndex]))) + pastPoint[thetaIndex]
        # spline interpolation
        else:
            points = np.asarray([[pastPoint[xIndex], pastPoint[yIndex]], [nextPoint[xIndex], nextPoint[yIndex]]])
            tangents = np.asarray([[np.cos(pastPoint[thetaIndex]), np.sin(pastPoint[thetaIndex])], [np.cos(nextPoint[thetaIndex]), np.sin(nextPoint[thetaIndex])]])
            tangents = tangents * constants.tangent_curviness
            nPoints, dim = points.shape

            dp = np.diff(points, axis=0)
            dp = np.linalg.norm(dp, axis=1)
            d = np.cumsum(dp)
            d = np.hstack([[0], d])
            l = d[-1]

            assert(len(points) == len(tangents))
            data = np.empty([nPoints, dim], dtype=object)
            for i, p in enumerate(points):
                t = tangents[i]
                assert(t is None or len(t) == dim)
                fuse = list(zip(p, t) if t is not None else zip(p,))
                data[i, :] = fuse

            xPoints = interpolate.BPoly.from_derivatives(d, data[:, 0])
            yPoints = interpolate.BPoly.from_derivatives(d, data[:, 1])
            deltaT = nextPoint[timeIndex] - pastPoint[timeIndex]
            xFunc = lambda t: xPoints(l * (t - pastPoint[timeIndex]) / deltaT)
            yFunc = lambda t: yPoints(l * (t - pastPoint[timeIndex]) / deltaT)
            thetaFunc = None

        return (xFunc, yFunc, thetaFunc)

    # Gets next target point - ((x, y, theta), dxdt, dydt)
    def controller_getNextTargetPoint(self, relativeTime, pastPoint, nextPoint, xFunc, yFunc, thetaFunc):
        if relativeTime >= nextPoint[timeIndex]:
            return ((nextPoint[xIndex], nextPoint[yIndex], nextPoint[thetaIndex]), 0, 0)
        if relativeTime < pastPoint[timeIndex]:
            return ((pastPoint[xIndex], pastPoint[yIndex], pastPoint[thetaIndex]), 0, 0)

        if thetaFunc is not None:
            x = xFunc(relativeTime)
            y = yFunc(relativeTime)
            theta = thetaFunc(relativeTime)
            dxdt = 0
            dydt = 0
        else:
            x = xFunc(relativeTime)
            y = yFunc(relativeTime)
            dxdt = derivative(xFunc, relativeTime, n=1, dx=dt)
            dydt = derivative(yFunc, relativeTime, n=1, dx=dt)
            if (pastPoint[thetaIndex] == nextPoint[thetaIndex]):
                theta = pastPoint[thetaIndex]
            else:
                theta = math.atan2(dydt, dxdt)

        return ((float(x), float(y), theta), dxdt, dydt)

    # Poses are tuples of (x, y, theta)
    def controller_getErrorRobotCoords(self, targetPose_global, robotPose_global):
        errorRobot_global = np.array([targetPose_global[xIndex] - robotPose_global[xIndex], targetPose_global[yIndex] - robotPose_global[yIndex]])
        robotTheta = robotPose_global[thetaIndex]
        rotationMatrix = np.array([[math.cos(robotTheta), -math.sin(robotTheta)], [math.sin(robotTheta), math.cos(robotTheta)]])
        invRotationMatrix = (rotationMatrix).T
        errorRobot_robot = invRotationMatrix @ errorRobot_global
        errorTheta = targetPose_global[thetaIndex] - robotPose_global[thetaIndex]
        errorTheta = math.atan2(math.sin(errorTheta), math.cos(errorTheta))
        return (float(errorRobot_robot[xIndex]), float(errorRobot_robot[yIndex]), errorTheta)

    # Returns (linear velocity, angular velocity)
    def controller_getFeedforwardTerm(self, relativeTime, xFunc, yFunc, thetaFunc, dxdt, dydt):
        if (relativeTime < self.robotPath[0][timeIndex]) or (relativeTime >= self.robotPath[-1][timeIndex]):
            return (0, 0)

        if thetaFunc is not None:
            linearVelocity = 0
            angularVelocity = derivative(thetaFunc, relativeTime, n=1, dx=dt)
        else:
            d2xdt2 = derivative(xFunc, relativeTime, n=2, dx=dt)
            d2ydt2 = derivative(yFunc, relativeTime, n=2, dx=dt)
            linearVelocity = math.sqrt(dxdt**2 + dydt**2)
            if (linearVelocity == 0):
                curvature = 0
            else:
                curvature = (dxdt * d2ydt2 - dydt * d2xdt2) / (linearVelocity ** 3)
            angularVelocity = linearVelocity * curvature
            if (self.forward == False):
                linearVelocity = -linearVelocity
                angularVelocity = 0
        return (linearVelocity, angularVelocity)

    # Returns (linear velocity, angular velocity)
    def controller_getFeedbackTerm(self):
        global Kpy
        errorV = self.robotError[xIndex] * Kpx + self.errorDiff_robot[xIndex] * Kdx
        if (self.forward == False):
            Kpy = 0.01
        errorOmega = self.robotError[yIndex] * Kpy + self.errorDiff_robot[yIndex] * Kdy + self.robotError[thetaIndex] * Kpth
        if (self.forward == False):
            errorOmega = errorOmega
            errorV = -errorV
        return (errorV, errorOmega)

    def controller_getWheelVelocities(self):
        velLeft = self.robotCommand[xIndex] - constants.half_wheel_base * self.robotCommand[yIndex]
        velRight = self.robotCommand[xIndex] + constants.half_wheel_base * self.robotCommand[yIndex]
        return (velLeft, velRight)


# ============================================================================
# CORNER-TO-CORNER TRAJECTORY GENERATOR & RUNNER
# ============================================================================

_last_net_err_time = 0.0

def _send_wheel_command(hw_num, vel_left, vel_right, em_cmd=None):
    global _last_net_err_time
    url = constants.get_robot_base_url(hw_num)

    # Convert linear velocity (mm/s) -> angular velocity -> servo PWM (90 = neutral)
    vel_left_ang = vel_left / constants.wheel_radius
    vel_right_ang = vel_right / constants.wheel_radius
    scale_factor = 7.5
    offset = 2

    left_pwm = 90 + (vel_left_ang * scale_factor)
    if vel_left_ang > 0:
        left_pwm += offset
    elif vel_left_ang < 0:
        left_pwm -= offset

    right_pwm = 90 - (vel_right_ang * scale_factor)
    if vel_right_ang > 0:
        right_pwm -= offset
    elif vel_right_ang < 0:
        right_pwm += offset

    left_pwm = int(min(max(left_pwm, 90 - 25), 90 + 25))
    right_pwm = int(min(max(right_pwm, 90 - 25), 90 + 25))

    req_timeout = (0.5, min(constants.ROBOT_REQUEST_TIMEOUT_S, 1.5))

    try:
        if em_cmd is not None and em_cmd != constants.ELECTROMAGNET_DONT_SEND:
            power = 1 if em_cmd == constants.ELECTROMAGNET_ENABLE else 0
            _http_session.post(
                url,
                data={"dtype": "pallet", "power": power},
                timeout=req_timeout,
            )

        _http_session.post(
            url,
            data={"dtype": "speed", "servo1": left_pwm, "servo2": right_pwm},
            timeout=req_timeout,
        )
    except requests.RequestException as exc:
        now = time.time()
        if now - _last_net_err_time >= 2.0:
            _last_net_err_time = now
            print(f"Robot HW #{hw_num} ({url}) network issue: {type(exc).__name__}")


def build_corner_to_corner_path(start_pose, target_xy, speed_mm_s=180.0, turn_rad_s=1.2):
    """
    Builds a trajectory [(x, y, theta, relative_time, tag), ...] from start_pose
    to the opposite corner target_xy for use with Controller.
    """
    sx, sy, stheta = float(start_pose[0]), float(start_pose[1]), float(start_pose[2])
    tx, ty = float(target_xy[0]), float(target_xy[1])

    dx = tx - sx
    dy = ty - sy
    dist = math.hypot(dx, dy)

    # Note: Controller negates y internally, so compute heading in flipped-y space
    target_theta = math.atan2(-dy, dx)
    dtheta = math.atan2(math.sin(target_theta - stheta), math.cos(target_theta - stheta))

    turn_duration = max(0.3, abs(dtheta) / turn_rad_s)
    drive_duration = max(0.5, dist / speed_mm_s)

    no_tag = getattr(constants, "ELECTROMAGNET_DONT_SEND", 0)
    return [
        [sx, sy, stheta, 0.0, no_tag],
        [sx, sy, target_theta, turn_duration, no_tag],
        [tx, ty, target_theta, turn_duration + drive_duration, no_tag],
    ]


def run_corner_to_corner():
    import cv2 as cv
    import cv_main

    constants.validate_fiducial_config()
    if os.environ.get("ROBOT_ENABLE_MOTORS", "0") != "1":
        raise RuntimeError("Set $env:ROBOT_ENABLE_MOTORS = '1' before running.")

    cv_sys = cv_main.CV()
    cv_sys.cv_InitComputerVision()

    fid = cv_sys.cv_fiducial
    tl_id, tr_id, bl_id, br_id = fid._cv_fiducial_findCornerFiducialOrdering()

    # Detect corner positions in flattened sandbox coordinates
    fid.cv_fiducial_generatePalletLocations(cv_sys.latestSandboxImage)
    corner_poses = {}
    for cid in (tl_id, tr_id, bl_id, br_id):
        if cid in fid.cv_fiducial_markerDict:
            corner_poses[cid] = fid.cv_fiducial_markerDict[cid][0:2]

    if len(corner_poses) < 4:
        w = int(fid.sandbox_width_mm or constants.CV_SANDBOX_HEIGHT)
        h = int(fid.sandbox_height_mm or constants.CV_SANDBOX_WIDTH)
        pad = 150
        corner_poses = {
            tl_id: (pad, pad),
            tr_id: (h - pad, pad),
            bl_id: (pad, w - pad),
            br_id: (h - pad, w - pad),
        }

    opposite_corner = {
        tl_id: corner_poses[br_id],
        br_id: corner_poses[tl_id],
        tr_id: corner_poses[bl_id],
        bl_id: corner_poses[tr_id],
    }

    controllers = {}  # robot_fiducial_id -> Controller instance
    targets = {}      # robot_fiducial_id -> (tx, ty)

    print("Camera ready. Waiting to detect robot ArUco markers to launch corner-to-corner drive...")

    try:
        while True:
            cv_sys.cv_runLocalizer()
            robot_poses, robot_ids = cv_sys.cv_GetRobotPositions()
            pose_map = dict(zip(robot_ids, robot_poses))

            all_finished = len(controllers) == len(constants.ROBOT_FIDUCIALS) and len(controllers) > 0

            for idx, r_fid in enumerate(constants.ROBOT_FIDUCIALS):
                hw_num = constants.ROBOT_HARDWARE_NUMBERS[idx]

                if r_fid not in pose_map:
                    _send_wheel_command(hw_num, 0.0, 0.0, constants.ELECTROMAGNET_DONT_SEND)
                    all_finished = False
                    continue

                curr_pose = pose_map[r_fid]

                # As soon as this robot's ArUco marker is detected, create its Controller path to the opposite corner
                if r_fid not in controllers:
                    nearest_cid = min(
                        corner_poses.keys(),
                        key=lambda cid: math.hypot(
                            curr_pose[0] - corner_poses[cid][0],
                            curr_pose[1] - corner_poses[cid][1],
                        ),
                    )
                    target_xy = opposite_corner[nearest_cid]
                    targets[r_fid] = target_xy
                    path = build_corner_to_corner_path(curr_pose, target_xy)
                    controllers[r_fid] = Controller(hw_num, path, forward=True)
                    print(
                        f"Robot {r_fid} (HW #{hw_num}) detected near corner {nearest_cid} -> "
                        f"driving to opposite corner {target_xy}"
                    )

                ctrl = controllers[r_fid]
                if not ctrl.finishedController:
                    all_finished = False
                    (vel_left, vel_right, em_cmd), _, _, _ = ctrl.controller_getRobotVelocities(curr_pose)
                    _send_wheel_command(hw_num, vel_left, vel_right, em_cmd)
                else:
                    _send_wheel_command(hw_num, 0.0, 0.0, constants.ELECTROMAGNET_DONT_SEND)

            # Live preview window
            viz = cv_sys.latestSandboxImage.copy()
            for r_fid, target_xy in targets.items():
                cv.circle(viz, (int(target_xy[0]), int(target_xy[1])), 25, (0, 255, 0), 4)
                if r_fid in pose_map:
                    rx, ry, _ = pose_map[r_fid]
                    cv.line(viz, (int(rx), int(ry)), (int(target_xy[0]), int(target_xy[1])), (255, 180, 0), 3)
            cv.imshow("Corner-to-Corner Controller", cv.resize(viz, (960, 720)))
            if cv.waitKey(1) & 0xFF == ord("q"):
                break

            if all_finished:
                print("All detected robots have reached their opposite corners!")
                break

            time.sleep(0.15)

    except KeyboardInterrupt:
        print("\nInterrupted — stopping robots...")
    finally:
        for hw_num in constants.ROBOT_HARDWARE_NUMBERS:
            try:
                _send_wheel_command(hw_num, 0.0, 0.0, constants.ELECTROMAGNET_DISABLE)
            except Exception:
                pass
        cv.destroyAllWindows()


if __name__ == "__main__":
    run_corner_to_corner()