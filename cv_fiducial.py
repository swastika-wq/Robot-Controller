import math
import cv2 as cv
import numpy as np
import os
import time
import constants
from constants import debugPrint

debug = True


class CV_Fiducial:
    def __init__(self):
        self.cv_fiducial_markerDict = {}
        self.cv_fiducial_cornerMarkerDict = {}
        self.cv_fiducial_warpedCornerMarkerDict = {}
        self.mm_per_pixel = None
        self.sandbox_height_mm = None
        self.sandbox_width_mm = None


    def cv_fiducial_getGoalPositionsByID(self):
        """
        Return goal poses mapped to their actual ArUco marker IDs.
        Missing markers are excluded without shifting other IDs.
        """

        goal_positions = {}

        for marker_id in constants.GOAL_FIDUCIALS:

            marker_data = self.cv_fiducial_markerDict.get(marker_id)

            if marker_data is None:
                continue

            goal_positions[int(marker_id)] = (
                float(marker_data[0]),
                float(marker_data[1]),
                float(marker_data[6])
            )

        return goal_positions


    def _build_aruco_detector(self):
        arucoDict = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        arucoParams = cv.aruco.DetectorParameters()

        # Widen adaptive thresholding to handle uneven room lighting and shadows
        arucoParams.adaptiveThreshWinSizeMin = 3
        arucoParams.adaptiveThreshWinSizeMax = 53
        arucoParams.adaptiveThreshWinSizeStep = 4

        # Allow smaller markers at the far edges of the sandbox
        arucoParams.minMarkerPerimeterRate = 0.015
        arucoParams.maxMarkerPerimeterRate = 4.0

        # Relax polygonal approximation & perspective distortion tolerances
        arucoParams.polygonalApproxAccuracyRate = 0.08
        arucoParams.perspectiveRemoveIgnoredMarginPerCell = 0.15

        # Refine corner accuracy for cleaner homography warping
        arucoParams.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX

        return cv.aruco.ArucoDetector(arucoDict, arucoParams)

    def cv_fiducial_setupSandbox(self, image_frame):
        if len(constants.CORNER_FIDUCIALS) != 4:
            raise ValueError(
                "CORNER_FIDUCIALS must contain exactly four marker IDs; "
                f"configured: {constants.CORNER_FIDUCIALS}"
            )
        if not self._cv_fiducial_detectSandboxCorners(image_frame):
            return None

        sandboxImage = self.cv_fiducial_flattenSandboxImage(image_frame)

        if constants.CV_DEBUG:
            cv.imshow("Sandbox Init Image", sandboxImage)
            cv.waitKey(0)

        return sandboxImage

    def _cv_fiducial_detectSandboxCorners(self, image_frame):
        self.cv_fiducial_cornerMarkerDict.clear()
        image_frame_annotated = image_frame.copy() if constants.CV_DEBUG else None

        arucoDetector = self._build_aruco_detector()
        corner_list, fiducial_ids, _ = arucoDetector.detectMarkers(image_frame)

        if len(corner_list) > 0:
            fiducial_ids = fiducial_ids.flatten()
            for (marker_corner, fiducial_id) in zip(corner_list, fiducial_ids):
                corner_pts = marker_corner.reshape((4, 2))
                (topLeft, topRight, bottomRight, bottomLeft) = corner_pts

                topRight = (int(topRight[0]), int(topRight[1]))
                bottomRight = (int(bottomRight[0]), int(bottomRight[1]))
                bottomLeft = (int(bottomLeft[0]), int(bottomLeft[1]))
                topLeft = (int(topLeft[0]), int(topLeft[1]))

                centerX = int((topLeft[0] + bottomRight[0]) / 2.0)
                centerY = int((topLeft[1] + bottomRight[1]) / 2.0)

                rvec = None
                tvec = None

                if fiducial_id in constants.CORNER_FIDUCIALS:
                    marker_length = float(constants.FIDUCIAL_WIDTH_MM)
                    half_length = marker_length / 2.0

                    marker_object_points = np.array([
                        [-half_length,  half_length, 0],
                        [ half_length,  half_length, 0],
                        [ half_length, -half_length, 0],
                        [-half_length, -half_length, 0]
                    ], dtype=np.float32)

                    marker_image_points = np.asarray(
                        marker_corner, dtype=np.float32
                    ).reshape(4, 2)

                    success, rvec, tvec = cv.solvePnP(
                        marker_object_points,
                        marker_image_points,
                        constants.CAMERA_MATRIX,
                        constants.DISTORTION_COEFFICIENTS,
                        flags=cv.SOLVEPNP_IPPE_SQUARE
                    )

                    if not success:
                        print("Could not estimate marker pose:", fiducial_id)
                        continue

                    rvec = rvec.flatten()
                    tvec = tvec.flatten()

                self.cv_fiducial_cornerMarkerDict[fiducial_id] = (
                    centerX, centerY, topLeft, topRight, bottomRight, bottomLeft, rvec, tvec
                )
        else:
            return False

        if constants.CV_DEBUG and image_frame_annotated is not None:
            for fiducial_id in self.cv_fiducial_cornerMarkerDict.keys():
                cv.circle(image_frame_annotated, self.cv_fiducial_cornerMarkerDict[fiducial_id][0:2], 4, (0, 0, 255), -1)
            cv.imshow("Corner Pose", image_frame_annotated)
            cv.waitKey(0)

        return set(constants.CORNER_FIDUCIALS).issubset(self.cv_fiducial_cornerMarkerDict.keys())

    def cv_fiducial_generatePalletLocations(self, sandbox_image):
        self.cv_fiducial_markerDict.clear()

        arucoDetector = self._build_aruco_detector()
        corner_list, fiducial_ids, _ = arucoDetector.detectMarkers(sandbox_image)

        detected_in_sandbox = [] if fiducial_ids is None else sorted(int(i) for i in fiducial_ids.flatten())
        print("IDs detected inside flattened sandbox:", detected_in_sandbox)

        if not any(rid in detected_in_sandbox for rid in constants.ROBOT_FIDUCIALS):
            cv.imwrite("debug_sandbox_warped.jpg", sandbox_image)
            print("Saved debug_sandbox_warped.jpg — open this image to inspect the warped field.")

        if len(corner_list) > 0:
            fiducial_ids = fiducial_ids.flatten()
            for (marker_corner, fiducial_id) in zip(corner_list, fiducial_ids):
                corner_pts = marker_corner.reshape((4, 2))
                (topLeft, topRight, bottomRight, bottomLeft) = corner_pts

                topRight = (int(topRight[0]), int(topRight[1]))
                bottomRight = (int(bottomRight[0]), int(bottomRight[1]))
                bottomLeft = (int(bottomLeft[0]), int(bottomLeft[1]))
                topLeft = (int(topLeft[0]), int(topLeft[1]))

                centerX = int((topLeft[0] + bottomRight[0]) / 2.0)
                centerY = int((topLeft[1] + bottomRight[1]) / 2.0)

                orientation = math.atan2(topLeft[1] - bottomLeft[1], topLeft[0] - bottomLeft[0])
                orientation += math.pi / 2
                orientation = math.atan2(math.sin(orientation), math.cos(orientation))
                orientation = orientation * -1

                if fiducial_id in constants.PALLET_FIDUCIALS:
                    centerX = centerX - (constants.CV_PALLET_CENTER_OFFSET * math.cos(orientation))
                    centerY = centerY + (constants.CV_PALLET_CENTER_OFFSET * math.sin(orientation))

                if fiducial_id in constants.GOAL_FIDUCIALS:
                    centerX = centerX - (constants.CV_GOAL_CENTER_OFFSET * math.cos(orientation))
                    centerY = centerY + (constants.CV_GOAL_CENTER_OFFSET * math.sin(orientation))

                self.cv_fiducial_markerDict[fiducial_id] = (
                    centerX, centerY, topLeft, topRight, bottomRight, bottomLeft, orientation
                )

    def _cv_fiducial_findCornerFiducialOrdering(self):
        cornerFiducialIDs = constants.CORNER_FIDUCIALS
        unsortedCornerFiducialCenters = []
        unsortedCornerFiducialCenterIDs = []

        if len(cornerFiducialIDs) != 4:
            raise ValueError(
                "Sandbox homography requires four configured corner marker IDs; "
                f"configured: {cornerFiducialIDs}"
            )

        missing = [
            fiducial_id for fiducial_id in cornerFiducialIDs
            if fiducial_id not in self.cv_fiducial_cornerMarkerDict
        ]
        if missing:
            detected = sorted(int(marker_id) for marker_id in self.cv_fiducial_cornerMarkerDict)
            raise RuntimeError(
                f"Missing sandbox corner marker IDs {missing}; detected IDs: {detected}"
            )

        for fiducialID in cornerFiducialIDs:
            unsortedCornerFiducialCenters.append(self.cv_fiducial_cornerMarkerDict[fiducialID][0:2])
            unsortedCornerFiducialCenterIDs.append(fiducialID)

        top_left = min(unsortedCornerFiducialCenters, key=lambda x: x[0] + x[1])
        top_right = max(unsortedCornerFiducialCenters, key=lambda x: x[0] - x[1])
        bottom_right = max(unsortedCornerFiducialCenters, key=lambda x: x[0] + x[1])
        bottom_left = min(unsortedCornerFiducialCenters, key=lambda x: x[0] - x[1])

        top_left_id = unsortedCornerFiducialCenterIDs[unsortedCornerFiducialCenters.index(top_left)]
        top_right_id = unsortedCornerFiducialCenterIDs[unsortedCornerFiducialCenters.index(top_right)]
        bottom_right_id = unsortedCornerFiducialCenterIDs[unsortedCornerFiducialCenters.index(bottom_right)]
        bottom_left_id = unsortedCornerFiducialCenterIDs[unsortedCornerFiducialCenters.index(bottom_left)]

        return top_left_id, top_right_id, bottom_left_id, bottom_right_id

    
    def cv_fiducial_flattenSandboxImage(self, image_frame):
        width = int(
            self.sandbox_width_mm
            if self.sandbox_width_mm is not None
            else constants.CV_SANDBOX_WIDTH
        )

        height = int(
            self.sandbox_height_mm
            if self.sandbox_height_mm is not None
            else constants.CV_SANDBOX_HEIGHT
        )

        buffer_width = int(
            width * constants.CV_SANDBOX_IMAGE_BUFFER_PERCENT / 2
        )
        buffer_height = int(
            height * constants.CV_SANDBOX_IMAGE_BUFFER_PERCENT / 2
        )

        destination_corners = np.array([
            [buffer_width, buffer_height],
            [width - 1 + buffer_width, buffer_height],
            [width - 1 + buffer_width, height - 1 + buffer_height],
            [buffer_width, height - 1 + buffer_height]
        ], dtype="float32")

        top_left_id, top_right_id, bottom_left_id, bottom_right_id = (
            self._cv_fiducial_findCornerFiducialOrdering()
        )

        fiducial_corners = np.array([
            self.cv_fiducial_cornerMarkerDict[top_left_id][0:2],
            self.cv_fiducial_cornerMarkerDict[top_right_id][0:2],
            self.cv_fiducial_cornerMarkerDict[bottom_right_id][0:2],
            self.cv_fiducial_cornerMarkerDict[bottom_left_id][0:2]
        ], dtype="float32")

        M = cv.getPerspectiveTransform(
            fiducial_corners,
            destination_corners
        )

        sandbox_image = cv.warpPerspective(
            image_frame,
            M,
            (
                width + buffer_width * 2,
                height + buffer_height * 2
            )
        )

        return sandbox_image


    def cv_fiducial_getGoalPositions(self):
        goalFiducialIDs = constants.GOAL_FIDUCIALS
        foundGoalFiducialPoses = []

        width = int(
            self.sandbox_width_mm
            if self.sandbox_width_mm is not None
            else constants.CV_SANDBOX_WIDTH
        )

        height = int(
            self.sandbox_height_mm
            if self.sandbox_height_mm is not None
            else constants.CV_SANDBOX_HEIGHT
        )

        buffer_width = int(
            width * constants.CV_SANDBOX_IMAGE_BUFFER_PERCENT / 2
        )

        buffer_height = int(
            height * constants.CV_SANDBOX_IMAGE_BUFFER_PERCENT / 2
        )

        for fiducialID in goalFiducialIDs:
            if fiducialID in self.cv_fiducial_markerDict:
                marker = self.cv_fiducial_markerDict[fiducialID]

                x_mm = float(marker[0]) - buffer_width
                y_mm = float(marker[1]) - buffer_height
                theta = float(marker[6])

                foundGoalFiducialPoses.append([
                    x_mm,
                    y_mm,
                    theta
                ])

        return foundGoalFiducialPoses


    def cv_fiducial_getGoalPositionsByID(self):
        goal_positions = {}

        width = int(
            self.sandbox_width_mm
            if self.sandbox_width_mm is not None
            else constants.CV_SANDBOX_WIDTH
        )

        height = int(
            self.sandbox_height_mm
            if self.sandbox_height_mm is not None
            else constants.CV_SANDBOX_HEIGHT
        )

        buffer_width = int(
            width * constants.CV_SANDBOX_IMAGE_BUFFER_PERCENT / 2
        )

        buffer_height = int(
            height * constants.CV_SANDBOX_IMAGE_BUFFER_PERCENT / 2
        )

        for marker_id in constants.GOAL_FIDUCIALS:
            marker = self.cv_fiducial_markerDict.get(marker_id)

            if marker is None:
                continue

            x_mm = float(marker[0]) - buffer_width
            y_mm = float(marker[1]) - buffer_height
            theta = float(marker[6])

            goal_positions[int(marker_id)] = (
                x_mm,
                y_mm,
                theta
            )

        return goal_positions


    def cv_fiducial_getPalletPositions(self):
        palletFiducialIDs = constants.PALLET_FIDUCIALS
        foundPalletFiducialIDs = []

        for fiducialID in palletFiducialIDs:
            if fiducialID in self.cv_fiducial_markerDict.keys():
                pose = list(self.cv_fiducial_markerDict[fiducialID][0:2]) + [self.cv_fiducial_markerDict[fiducialID][6]]
                foundPalletFiducialIDs.append(pose)

        return foundPalletFiducialIDs

 
    def cv_fiducial_getRobotPositions(self):
        robotFiducialIDs = constants.ROBOT_FIDUCIALS

        foundRobotFiducialPoses = []
        foundRobotFiducialIds = []

        width = int(
            self.sandbox_width_mm
            if self.sandbox_width_mm is not None
            else constants.CV_SANDBOX_WIDTH
        )

        height = int(
            self.sandbox_height_mm
            if self.sandbox_height_mm is not None
            else constants.CV_SANDBOX_HEIGHT
        )

        buffer_width = int(
            width * constants.CV_SANDBOX_IMAGE_BUFFER_PERCENT / 2
        )

        buffer_height = int(
            height * constants.CV_SANDBOX_IMAGE_BUFFER_PERCENT / 2
        )

        for fiducialID in robotFiducialIDs:
            if fiducialID in self.cv_fiducial_markerDict:
                marker = self.cv_fiducial_markerDict[fiducialID]

                x_mm = float(marker[0]) - buffer_width
                y_mm = float(marker[1]) - buffer_height
                theta = float(marker[6])

                foundRobotFiducialPoses.append([
                    x_mm,
                    y_mm,
                    theta
                ])

                foundRobotFiducialIds.append(fiducialID)

        return foundRobotFiducialPoses, foundRobotFiducialIds
