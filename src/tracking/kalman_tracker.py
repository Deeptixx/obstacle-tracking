
import numpy as np
from scipy.optimize import linear_sum_assignment

class Track:
    def __init__(self, track_id, position, detection_index=None):
        self.track_id = track_id
        self.detection_index = detection_index

        # State: [x, y, vx, vy]
        self.state = np.array([
            position[0],
            position[1],
            0.0,
            0.0
        ], dtype=float)

        self.P = np.eye(4) * 10.0

        self.age = 1
        self.hits = 1
        self.missed = 0

        self.kf_F = np.eye(4)

        self.kf_H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)

        self.Q = np.eye(4) * 0.05
        self.R = np.eye(2) * 0.5

    def predict(self, dt):
        # No detection has been associated yet in this frame
        self.detection_index = None

        self.kf_F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

        self.state = self.kf_F @ self.state

        self.P = (
            self.kf_F @ self.P @ self.kf_F.T
            + self.Q
        )

        self.age += 1
        self.missed += 1

    def update(self, position, detection_index=None):
        z = np.array(position[:2], dtype=float)

        innovation = z - self.kf_H @ self.state

        S = (
            self.kf_H @ self.P @ self.kf_H.T
            + self.R
        )

        K = (
            self.P @ self.kf_H.T
            @ np.linalg.inv(S)
        )

        self.state = self.state + K @ innovation

        I = np.eye(4)

        # Joseph-form covariance update
        self.P = (
            (I - K @ self.kf_H) @ self.P
            @ (I - K @ self.kf_H).T
            + K @ self.R @ K.T
        )

        self.hits += 1
        self.missed = 0
        self.detection_index = detection_index


class KalmanTracker:
    def __init__(
        self,
        max_distance=3.0,
        max_missed=5,
        min_hits=2
    ):
        self.tracks = []
        self.next_id = 1

        self.max_distance = max_distance
        self.max_missed = max_missed
        self.min_hits = min_hits

    def update(self, detections, dt=0.1):
        """
        detections: list of obstacle dictionaries.
                    Each must contain a 'centroid' field.

        dt: time between frames in seconds.
        """

        dt = max(float(dt), 1e-3)

        # 1. Predict existing tracks
        for track in self.tracks:
            track.predict(dt)

        # 2. Handle empty detections
        if len(detections) == 0:
            self.tracks = [
                track for track in self.tracks
                if track.missed <= self.max_missed
            ]

            return self.get_active_tracks()

        # 3. Extract measurement positions
        measurements = np.array([
            detection["centroid"][:2]
            for detection in detections
        ], dtype=float)

        # 4. Initialize tracks on the first frame
        if len(self.tracks) == 0:
            for detection_index, position in enumerate(measurements):
                self.tracks.append(
                    Track(
                        self.next_id,
                        position,
                        detection_index=detection_index
                    )
                )

                self.next_id += 1

            return self.get_active_tracks()

        # 5. Calculate association cost matrix
        cost_matrix = np.zeros(
            (len(self.tracks), len(measurements))
        )

        for i, track in enumerate(self.tracks):
            for j, measurement in enumerate(measurements):
                cost_matrix[i, j] = np.linalg.norm(
                    track.state[:2] - measurement
                )

        # 6. Hungarian assignment
        rows, cols = linear_sum_assignment(cost_matrix)

        matched_detections = set()

        for row, col in zip(rows, cols):
            distance = cost_matrix[row, col]

            if distance <= self.max_distance:
                self.tracks[row].update(
                    measurements[col],
                    detection_index=col
                )

                matched_detections.add(col)

        # 7. Create tracks for unmatched detections
        for j, measurement in enumerate(measurements):
            if j not in matched_detections:
                self.tracks.append(
                    Track(
                        self.next_id,
                        measurement,
                        detection_index=j
                    )
                )

                self.next_id += 1

        # 8. Remove expired tracks
        self.tracks = [
            track for track in self.tracks
            if track.missed <= self.max_missed
        ]

        return self.get_active_tracks()

    def get_active_tracks(self):
        results = []

        for track in self.tracks:
            if track.hits >= self.min_hits:
                results.append({
                    "track_id": track.track_id,
                    "detection_index": track.detection_index,
                    "x": float(track.state[0]),
                    "y": float(track.state[1]),
                    "vx": float(track.state[2]),
                    "vy": float(track.state[3]),
                    "age": track.age,
                    "hits": track.hits,
                    "missed": track.missed
                })

        return results

