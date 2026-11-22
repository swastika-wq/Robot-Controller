from constants import CV_SANDBOX_HEIGHT, CV_SANDBOX_WIDTH
import constants
import numpy as np
import requests
import mainHelper
from cv_main import CV, stopCamera
from controller_main import Controller
import threading
import time as time
import math
import os
import sys
import signal
import cv2 as cv

def main():
    # The native extension is built separately with build_windows.ps1.
    build_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build")
    if build_dir not in sys.path:
        sys.path.insert(0, build_dir)
    import planner

    computerVision = CV()

    # call this when the cameras are setup
    computerVision.cv_InitComputerVision()

    computerVision.cv_runLocalizer()
    robotPoses, robotfiducialIds = computerVision.cv_GetRobotPositions()
    if not robotPoses:
        raise RuntimeError("No robot fiducials detected. Check ROBOT_FIDUCIALS and the camera view.")
    if len(robotPoses) != len(robotfiducialIds):
        raise RuntimeError("Robot pose/marker-ID count mismatch.")
    if len(robotPoses) > len(constants.ROBOT_HARDWARE_NUMBERS):
        raise RuntimeError("ROBOT_HARDWARE_NUMBERS does not map every configured robot fiducial.")

    # init the planner
    planner.Planner_Init(len(robotPoses))

    map_size = (CV_SANDBOX_WIDTH, CV_SANDBOX_HEIGHT)

    # gloabls for viz
    # init viz
    paths = []
    targetPoses = []
    velRightLinears = []
    velLeftLinears = []
    robotPoses = []
    run_thread = [False]
    latestSandboxImage = [None]
    vizImage = [None]


    # The idea behind while true here is that we want the system to keep running till all the 
    # tasks are done. So even if there are fewer robots than pallets, multiple planning loops 
    # can occur till all the pallets are picked up and placed where they should be.

    while(True):
        computerVision.cv_runLocalizer()
        robotPoses, robotfiducialIds = computerVision.cv_GetRobotPositions()

        # print robotPoses
        for pose in robotPoses:
            print("Robot Pose: ", pose)

        palletPoses = computerVision.cv_GetPalletPositions()
        if not palletPoses:
            print("No pallet fiducials detected; no task can be planned.")
            return

        # print out pallet poses
        for pose in palletPoses:
 # set the goal poses (replicate a single shared goal across all pallets if needed)
            goalPoses = computerVision.cv_GetGoalFiducials()
            if not goalPoses:
                raise RuntimeError("No goal fiducials detected. Check ROBOT_GOAL_FIDUCIALS.")
            if len(goalPoses) == 1 and len(palletPoses) > 1:
                goalPoses = [goalPoses[0] for _ in range(len(palletPoses))]
            elif len(goalPoses) < len(palletPoses):
                raise RuntimeError(
                    f"Found {len(palletPoses)} pallets but only {len(goalPoses)} goals. "
                    "Check PALLET_FIDUCIALS and GOAL_FIDUCIALS."
                )


        # print out the goalPoses
        for pose in goalPoses:
            print("Goal Pose: ", pose)

        paths = planner.Planner_GeneratePaths(map_size, robotPoses, palletPoses, goalPoses)

        for path in paths:
            mainHelper.preconditionPath(path)

        # Hardware motion is opt-in. Perception and planning can be tested safely first.
        if os.environ.get("ROBOT_ENABLE_MOTORS", "0") != "1":
            print("MOTOR OUTPUT DISABLED. Planned paths:")
            for robot_id, path in enumerate(paths):
                print(f"Robot {robot_id}: {len(path)} waypoints")
            print("Set ROBOT_ENABLE_MOTORS=1 only after verifying the robot, workspace, and emergency stop.")
            return

        # Exit if there are no paths for the robots
        allPathsEmpty = True
        for path in paths:
            if len(path) > 2:
                allPathsEmpty = False
        if allPathsEmpty:
            print("All robots are done")
            exit()

        threads = []
        robotNumber = len(paths)
        robotCommands = [(0,0,constants.ELECTROMAGNET_DONT_SEND) for _ in range(robotNumber)]
        thread_stop = threading.Event()
        communication_failed = [False]
        vision_failed = [False]
        shutdown_requested = [False]

        def request_shutdown(signum, frame):
            shutdown_requested[0] = True
            run_thread[0] = False
            thread_stop.set()

        signal.signal(signal.SIGINT, request_shutdown)

        # TODO: this function should be moved to a different file
        # This function is a threaded function and is responsible for sending commands to the robots
        def Main_RequestsThreading(robotId):
            fiducialId = robotfiducialIds[robotId]
            robotHwNumber = constants.ROBOT_HARDWARE_NUMBERS[constants.ROBOT_FIDUCIALS.index(fiducialId)]
            url = constants.get_robot_base_url(robotHwNumber)
            session = requests.Session()
            session.headers.update({'Connection': 'Keep-Alive', 'Keep-Alive': "timeout=5, max=10000000000"})
            while not thread_stop.is_set():
                if not run_thread[0]:
                    time.sleep(0.005)
                    continue
                velLeftLinear = robotCommands[robotId][0]
                velRightLinear = robotCommands[robotId][1]
                velLeftAng = velLeftLinear / constants.wheel_radius
                velRightAng = velRightLinear / constants.wheel_radius
                electromagnet_command = robotCommands[robotId][2]
                offset = 2
                # convert angular velocity to pwm
                scaleFactor = 7.5 # 1 PWM Duty Cycle = 7.5 mm/s

                leftPWM = 90 + (velLeftAng * scaleFactor)
                if velLeftAng > 0:
                    leftPWM += offset
                elif velLeftAng < 0:
                    leftPWM -= offset

            
                rightPWM = 90 - (velRightAng * scaleFactor)
                if velRightAng > 0:
                    rightPWM -= offset
                elif velRightAng < 0:
                    rightPWM += offset
                
                leftPWM = min(max(leftPWM, 90-25), 90+25)
                rightPWM = min(max(rightPWM, 90-25), 90+25)

                try:
                    if (electromagnet_command != constants.ELECTROMAGNET_DONT_SEND):
                        emJson = {"dtype": "pallet",
                                "power": (1 if electromagnet_command == constants.ELECTROMAGNET_ENABLE else 0)}
                        session.post(url, data=emJson, timeout=constants.ROBOT_REQUEST_TIMEOUT_S).raise_for_status()

                    servoJson = {"dtype": "speed",
                                "servo1": int(leftPWM),
                                "servo2": int(rightPWM)
                            }
                    session.post(url, data=servoJson, timeout=constants.ROBOT_REQUEST_TIMEOUT_S).raise_for_status()
                except requests.RequestException as exc:
                    print(f"Robot {robotId} communication failure: {exc}")
                    communication_failed[0] = True
                    thread_stop.set()
                    break
                time.sleep(1.0 / 30.0)
            # Always request neutral motor PWM and magnet-off when the sender exits.
            try:
                session.post(url, data={"dtype": "speed", "servo1": 90, "servo2": 90},
                             timeout=constants.ROBOT_REQUEST_TIMEOUT_S)
                session.post(url, data={"dtype": "pallet", "power": 0},
                             timeout=constants.ROBOT_REQUEST_TIMEOUT_S)
            except requests.RequestException:
                print(f"Robot {robotId}: unable to confirm stop command; use the physical emergency stop.")
            session.close()

        for i in range(robotNumber):
            thread = threading.Thread(target=Main_RequestsThreading, args=(i,), daemon=True)
            threads.append(thread)
            thread.start()

        # initialize controllers when path planner is done
        controllers = [Controller(i, paths[i]) for i in range(robotNumber)]
        allControllersDone = True

        # control loop
        while True:  
            start = time.time()
            computerVision.cv_runLocalizer()
            robotPoses, liveRobotIds = computerVision.cv_GetRobotPositions()
            if len(robotPoses) != robotNumber or set(liveRobotIds) != set(robotfiducialIds):
                print("Robot localization lost. Stopping all motor commands.")
                vision_failed[0] = True
                thread_stop.set()
                break
            palletPoses = computerVision.cv_GetPalletPositions() # NOTE right now we are using fiducial ID 2
            latestSandboxImage[0] = computerVision.cv_getLatestSandboxImage()
            targetPoses = []
            velRightLinears = []
            velLeftLinears = []
            run_thread[0] = False
            for i in range(robotNumber):#TODO: change later
                robotCommand, targetPose, ffterm, fbkterm = controllers[i].controller_getRobotVelocities(robotPoses[i])
                targetPoses.append(targetPose)
                robotCommands[i] = robotCommand
                velLeftLinear, velRightLinear, electromagnet_command = robotCommand
                velRightLinears.append(velRightLinear)
                velLeftLinears.append(velLeftLinear)
                allControllersDone = allControllersDone and controllers[i].finishedController

            run_thread[0] = True
            computerVision.cv_visualize(paths, targetPoses, velRightLinears, velLeftLinears, ffterm, fbkterm)
            if (np.shape(vizImage[0]) > (0,0)):
                print(np.shape(vizImage[0]))
                cv.imshow("Visualizer", vizImage[0])
                cv.waitKey(1)
            end = time.time()
            # print("Frame Rate: ", 1 / (end - start))

            if allControllersDone:
                print("Finished main loop")
                time.sleep(0.5)
                # implement call to backup and rotate
            
                computerVision.cv_runLocalizer()
                robotPoses, liveRobotIds = computerVision.cv_GetRobotPositions()
                if len(robotPoses) != robotNumber or set(liveRobotIds) != set(robotfiducialIds):
                    print("Robot localization lost before backup maneuver. Stopping.")
                    vision_failed[0] = True
                    thread_stop.set()
                    break

                # figure out which robots have non-empty paths
                robotsWithPaths = []
                for robotId in range(robotNumber):
                    if len(paths[robotId]) > 0:
                        robotsWithPaths.append(robotId)
                        
                # really jank approach to making the robots backup and rotate 
                # after they drop off a pallet
                backupPaths = []
                for robotId in robotsWithPaths:
                    startPoint = robotPoses[robotId]
                    startPoint[2] += math.pi
                    startPoint[2] = math.atan2(math.sin(startPoint[2]), math.cos(startPoint[2]))
                    startPoint.append(0)
                    startPoint.append(0) # initial timestep and tag
                    backupPoint = startPoint.copy()
                    backupPoint[0] = backupPoint[0] + np.cos(backupPoint[2]) * constants.BACKUP_TIME * 10
                    backupPoint[1] = backupPoint[1] - np.sin(backupPoint[2]) * constants.BACKUP_TIME * 10
                    backupPoint[3] += constants.BACKUP_TIME

                    path = [startPoint, backupPoint]
                    pathDuration = backupPoint[3]
                    controllers[robotId] = Controller(robotId, path, False)
                
                # run controller for 7 seconds to rotate
                startRotate = time.time()
                while(time.time() - startRotate < pathDuration + 1): # one extra second to close the error
                    computerVision.cv_runLocalizer()
                    robotPoses, liveRobotIds = computerVision.cv_GetRobotPositions()
                    if len(robotPoses) != robotNumber or set(liveRobotIds) != set(robotfiducialIds):
                        print("Robot localization lost during backup maneuver. Stopping.")
                        vision_failed[0] = True
                        thread_stop.set()
                        break
                    # TODO: change later
                    targetBackupPoses = []
                    velRightLinears = []
                    velLeftLinears = []
                    for i in range(robotNumber):
                        robotCommand, targetPose, ffterm, fbkterm = controllers[i].controller_getRobotVelocities(robotPoses[i])
                        targetBackupPoses.append(targetPose)
                        robotCommands[i] = robotCommand
                        velLeftLinear, velRightLinear, electromagnet_command = robotCommand
                        velRightLinears.append(velRightLinear)
                        velLeftLinears.append(velLeftLinear)

                    computerVision.cv_visualize(paths, targetBackupPoses, velRightLinears, velLeftLinears, ffterm, fbkterm)
                
                thread_stop.set()
                run_thread[0] = False
                for thread in threads:
                    thread.join(timeout=1.0)
                break
            #exit and replan all the paths
            allControllersDone = True

        if shutdown_requested[0] or communication_failed[0] or vision_failed[0]:
            thread_stop.set()
            run_thread[0] = False
            for thread in threads:
                thread.join(timeout=1.0)
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Operator interrupted the program.")
    finally:
        stopCamera()
