"""
One-shot sandbox vision: find the four corner markers, flatten the camera
image into a top-down view of the sandbox and read the poses of the robot,
goal and pallet markers from it.

Conventions (the same as robotcontrol.py and the C++ planner):
  * the flattened image has 1 pixel = 1 mm, so positions are in MILLIMETRES
    (robotcontrol.py works in centimetres: divide by 10);
  * the origin is the top-left sandbox corner, X to the right, Y DOWNWARD;
    every position returned here has the image buffer already subtracted;
  * the heading is in radians, measured CLOCKWISE on screen: atan2(dy, dx) of
    the marker's top edge in that y-down frame (0 = marker upright).

The detector below is deliberately more tolerant (and slower) than the one
in robotcontrol.py, which has to keep up with the live camera.
"""

import math
import cv2 as cv
import numpy as np
import constants


class CV_Fiducial:
    def __init__(self):
        self.cv_fiducial_markerDict = {}
        self.cv_fiducial_cornerMarkerDict = {}
        self.cv_fiducial_warpedCornerMarkerDict = {}
        self.mm_per_pixel = None
        self.sandbox_height_mm = None
        self.sandbox_width_mm = None


    def _sandbox_geometry(self):
        """(width_mm, height_mm, buffer_width_mm, buffer_height_mm)."""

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

        return width, height, buffer_width, buffer_height

    @staticmethod
    def _marker_center_and_heading(corner_pts):
        """
        Centre (mean of the four corners) and heading of a marker given its
        corners [topLeft, topRight, bottomRight, bottomLeft] in image
        coordinates (y down). Heading = atan2 of the top edge: clockwise
        positive, the same convention as robotcontrol.py and the planner.
        """

        corner_pts = np.asarray(corner_pts, dtype=float).reshape(4, 2)

        center_x = float(corner_pts[:, 0].mean())
        center_y = float(corner_pts[:, 1].mean())

        top_left, top_right = corner_pts[0], corner_pts[1]

        heading = math.atan2(
            top_right[1] - top_left[1],
            top_right[0] - top_left[0]
        )

        return center_x, center_y, heading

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
                centerX, centerY, _ = self._marker_center_and_heading(corner_pts)
                (topLeft, topRight, bottomRight, bottomLeft) = corner_pts

                topRight = (int(topRight[0]), int(topRight[1]))
                bottomRight = (int(bottomRight[0]), int(bottomRight[1]))
                bottomLeft = (int(bottomLeft[0]), int(bottomLeft[1]))
                topLeft = (int(topLeft[0]), int(topLeft[1]))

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
                center = self.cv_fiducial_cornerMarkerDict[fiducial_id][0:2]
                cv.circle(image_frame_annotated, (int(center[0]), int(center[1])), 4, (0, 0, 255), -1)
            cv.imshow("Corner Pose", image_frame_annotated)
            cv.waitKey(0)

        return set(constants.CORNER_FIDUCIALS).issubset(self.cv_fiducial_cornerMarkerDict.keys())

    def cv_fiducial_generatePalletLocations(self, sandbox_image):
        self.cv_fiducial_markerDict.clear()

        arucoDetector = self._build_aruco_detector()
        corner_list, fiducial_ids, _ = arucoDetector.detectMarkers(sandbox_image)

        detected_in_sandbox = [] if fiducial_ids is None else sorted(int(i) for i in fiducial_ids.flatten())
        if constants.CV_DEBUG:      # per-frame output only when debugging
            print("IDs detected inside flattened sandbox:", detected_in_sandbox)

            if not any(rid in detected_in_sandbox for rid in constants.ROBOT_FIDUCIALS):
                cv.imwrite("debug_sandbox_warped.jpg", sandbox_image)
                print("Saved debug_sandbox_warped.jpg")

        if len(corner_list) > 0:
            fiducial_ids = fiducial_ids.flatten()
            for (marker_corner, fiducial_id) in zip(corner_list, fiducial_ids):
                corner_pts = marker_corner.reshape((4, 2))
                centerX, centerY, orientation = self._marker_center_and_heading(corner_pts)
                (topLeft, topRight, bottomRight, bottomLeft) = corner_pts

                topRight = (int(topRight[0]), int(topRight[1]))
                bottomRight = (int(bottomRight[0]), int(bottomRight[1]))
                bottomLeft = (int(bottomLeft[0]), int(bottomLeft[1]))
                topLeft = (int(topLeft[0]), int(topLeft[1]))

                # Shift the marker centre to the centre of the physical object
                # by the configured offset, BACKWARDS along the heading (y down).
                if fiducial_id in constants.PALLET_FIDUCIALS:
                    centerX = centerX - (constants.CV_PALLET_CENTER_OFFSET * math.cos(orientation))
                    centerY = centerY - (constants.CV_PALLET_CENTER_OFFSET * math.sin(orientation))

                if fiducial_id in constants.GOAL_FIDUCIALS:
                    centerX = centerX - (constants.CV_GOAL_CENTER_OFFSET * math.cos(orientation))
                    centerY = centerY - (constants.CV_GOAL_CENTER_OFFSET * math.sin(orientation))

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
        width, height, buffer_width, buffer_height = self._sandbox_geometry()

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
        """Goal poses [x_mm, y_mm, theta_rad] (no IDs; use ...ByID for those)."""

        goalFiducialIDs = constants.GOAL_FIDUCIALS
        foundGoalFiducialPoses = []

        _, _, buffer_width, buffer_height = self._sandbox_geometry()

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
        """
        Goal poses (x_mm, y_mm, theta_rad) keyed by their ArUco marker ID.
        Missing markers are left out without shifting the other IDs.
        """

        goal_positions = {}

        _, _, buffer_width, buffer_height = self._sandbox_geometry()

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
        """
        Pallet poses [x_mm, y_mm, theta_rad], in the same sandbox frame as the
        robot and goal poses (image buffer subtracted).
        """

        palletFiducialIDs = constants.PALLET_FIDUCIALS
        foundPalletPoses = []

        _, _, buffer_width, buffer_height = self._sandbox_geometry()

        for fiducialID in palletFiducialIDs:
            marker = self.cv_fiducial_markerDict.get(fiducialID)

            if marker is None:
                continue

            foundPalletPoses.append([
                float(marker[0]) - buffer_width,
                float(marker[1]) - buffer_height,
                float(marker[6])
            ])

        return foundPalletPoses

    def cv_fiducial_getPalletPositionsByID(self):
        """Pallet poses (x_mm, y_mm, theta_rad) keyed by marker ID."""

        pallet_positions = {}

        _, _, buffer_width, buffer_height = self._sandbox_geometry()

        for fiducialID in constants.PALLET_FIDUCIALS:
            marker = self.cv_fiducial_markerDict.get(fiducialID)

            if marker is None:
                continue

            pallet_positions[int(fiducialID)] = (
                float(marker[0]) - buffer_width,
                float(marker[1]) - buffer_height,
                float(marker[6])
            )

        return pallet_positions

 
    def cv_fiducial_getRobotPositions(self):
        """Robot poses [x_mm, y_mm, theta_rad] and the matching marker IDs."""

        robotFiducialIDs = constants.ROBOT_FIDUCIALS

        foundRobotFiducialPoses = []
        foundRobotFiducialIds = []

        _, _, buffer_width, buffer_height = self._sandbox_geometry()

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