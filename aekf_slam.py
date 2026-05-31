import numpy as np
def calculate_dynamic_R(window_data, H_k, P_pred, R_default):
    """
    Dynamically calculates the R matrix based on the last N innovation data points from the time window.
    """
    # Step 1: Compute the empirical covariance matrix of the innovation sequence (last N steps) (C_y)
    # rowvar=False indicates that each column represents a variable (range, bearing)
    C_y = np.cov(window_data, rowvar=False) 
    
    # Step 2: Calculate the expected innovation covariance (H * P_pred * H^T)
    # The @ operator is used for matrix multiplication in NumPy
    H_P_Ht = H_k @ P_pred @ H_k.T 
    
    # Step 3: Extract the newly adapted measurement noise matrix R_k
    R_new = C_y - H_P_Ht
    
    # SAFETY (Numerical Safeguard): 
    # In real-world data, the subtraction operation can produce a negative matrix, causing filter divergence.
    # We ensure the diagonal elements of the matrix do not fall below zero (maintaining positive-definiteness).
    R_new = np.maximum(R_new, np.eye(R_new.shape[0]) * 1e-4) 
    
    # To prevent excessive fluctuations, a weighted combination (Smoothing) with the standard R can be applied.
    # 70% newly calculated R, 30% reliable standard R
    alpha = 0.3 
    R_adaptive = (1 - alpha) * R_new + alpha * R_default
    
    return R_adaptive

from collections import deque

class InnovationWindow:
    def __init__(self, window_size):
        # window_size (N): Number of recent steps to keep in memory
        self.window_size = window_size
        
        # FIFO logic: By setting maxlen, when the list is full and a new element is added, 
        # the oldest element is automatically removed from memory.
        self.innovations = deque(maxlen=window_size)

    def add_innovation(self, y_k):
        """Appends the incoming innovation (error) vector to the window."""
        self.innovations.append(y_k)

    def is_full(self):
        """We will not start dynamically updating the Q and R matrices until the window is completely full."""
        return len(self.innovations) == self.window_size

    def get_recent_innovations(self):
        """Returns all data in the window as a NumPy array for matrix calculations."""
        return np.array(self.innovations)

import slam_utils
import tree_extraction
import numpy as np
from scipy.stats.distributions import chi2
from typing import Any, Dict, List, Sequence, Tuple
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-laser-range",
        type=float,
        default=75.0,
        help="Maximum laser range (meters).",
    )

    parser.add_argument(
        "--no-plot",
        dest="do_plot",
        action="store_false",
        default=True,
        help="Disable plotting",
    )

    parser.add_argument(
        "--no-raw-laser",
        dest="plot_raw_laser",
        action="store_false",
        default=True,
        help="Disable raw laser plotting",
    )

    parser.add_argument(
        "--no-map-covariances",
        dest="plot_map_covariances",
        action="store_false",
        default=True,
        help="Disable landmark covariance ellipses",
    )
    args = parser.parse_args()

    odo_data = slam_utils.read_data_file("./data/ODO.txt")
    gps_data = slam_utils.read_data_file("./data/GPS.txt")
    laser_data = slam_utils.read_data_file("./data/LASER.txt")

    events = []
    events.extend([("odo", x) for x in odo_data])
    events.extend([("gps", x) for x in gps_data])
    events.extend([("laser", x) for x in laser_data])
    events = sorted(events, key=lambda x: x[1][0])

    # Bicycle (Ackermann) kinematic model parameters used in the motion model.
    # L: Wheelbase (distance between front and rear axle)
    # H: offset relating steering encoder to vehicle center velocity model
    # a, b: offsets describing where your reference point is relative to
    # axles / sensors
    vehicle_params = {"a": 3.78, "b": 0.50, "L": 2.83, "H": 0.76}

    filter_params = {
        "max_laser_range": args.max_laser_range,
        "do_plot": args.do_plot,
        "plot_raw_laser": args.plot_raw_laser,
        "plot_map_covariances": args.plot_map_covariances,
    }

    # xy: expected value of motion uncertainty
    # phi: amount of uncertainty in heading
    # gps, range, bearing: measurement noises in meters
    sigmas = {
        "xy": 0.05,
        "phi": 0.5 * np.pi / 180,
        "gps": 3,
        "range": 0.5,
        "bearing": 5 * np.pi / 180,
    }

    # An EKF keeps,
    # a mean 'x', (best guess of the state) and
    # a covariance matrix 'P', (uncertainty of the guess)
    ekf_state = {
        "x": np.array([gps_data[0, 1], gps_data[0, 2], 36 * np.pi / 180]),
        "P": np.diag([0.1, 0.1, 1]),
        "num_landmarks": 0,
        "window": InnovationWindow(window_size=15),
    }

    try:
        ekf_slam(events, ekf_state, vehicle_params, filter_params, sigmas)
    except KeyboardInterrupt:
        pass


def ekf_slam(
    events: Sequence[Tuple[str, Any]],
    ekf_state_0: Dict[str, Any],
    vehicle_params: Dict[str, Any],
    filter_params: Dict[str, Any],
    sigmas: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run the EKF-SLAM algorithm over a sequence of events (odometry, GPS,
    and landmark observations). The filter alternates between prediction using
    odometry and correction using GPS and range-bearing landmark measurements.

    Args:
        events (Sequence[Tuple[str, Any]]):
            Time-ordered list of events. Each entry is a tuple
            (event_type, data), where event_type specifies the sensor/update
            type and data contains the corresponding measurement.

        ekf_state_0 (Dict[str, Any]):
            Initial EKF(-SLAM) state dictionary containing:
                - "x": initial mean state vector
                - "P": initial state covariance matrix
                - "num_landmarks": initial number of mapped landmarks

        vehicle_params (Dict[str, float]):
            Vehicle-specific motion parameters / kinematic constants.

        filter_params (Dict[str, Any]):
            Filter configuration parameters for visualization.

        sigmas (Dict[str, float]):
            Noise standard deviations used by the EKF. Expected keys:
                - "xy" (m): motion noise in x/y for prediction
                - "phi" (rad): motion noise in heading for prediction
                - "gps" (m): GPS position measurement noise
                - "range" (m): landmark range measurement noise
                - "bearing" (rad): landmark bearing measurement noise

    Returns:
        ekf_state (Dict[str, Any]):
            Final EKF-SLAM state after processing all events, containing the
            estimated state vector ("x"), covariance ("P"), and number of
            landmarks.
    """
    last_timestep = None
    plot = None

    ekf_state = {
        "x": ekf_state_0["x"].copy(),
        "P": ekf_state_0["P"].copy(),
        "num_landmarks": ekf_state_0["num_landmarks"],
    }

    state_history = {
        "t": [0],
        "x": ekf_state["x"],
        "P": np.diag(ekf_state["P"]),
    }

    if filter_params["do_plot"]:
        plot = slam_utils.init_plot()

    for event_type, data in events:
        timestep = data[0]

        if event_type == "laser":
            scan = data[1:]
            trees = tree_extraction.extract_trees(scan, filter_params)
            assoc = compute_data_association(ekf_state, trees, sigmas)
            ekf_state = laser_update(trees, assoc, ekf_state, sigmas)

            if filter_params["do_plot"]:
                slam_utils.do_plot(
                    state_history["x"],
                    ekf_state,
                    trees,
                    scan,
                    assoc,
                    plot,
                    filter_params,
                )
        elif event_type == "gps":
            gps = data[1:]

            ekf_state = gps_update(gps, ekf_state, sigmas)
        else:  # odometry
            u = data[1:]
            if not last_timestep:
                last_timestep = timestep

            dt = timestep - last_timestep
            ekf_state = odom_predict(u, dt, ekf_state, vehicle_params, sigmas)
            last_timestep = timestep

            state_history["x"] = np.vstack(
                (state_history["x"], ekf_state["x"][0:3])
            )
            state_history["P"] = np.vstack(
                (state_history["P"], np.diag(ekf_state["P"][:3, :3]))
            )
            state_history["t"].append(timestep)

    return state_history


def motion_model(
    u: np.ndarray,
    dt: float,
    ekf_state: Dict[str, Any],
    vehicle_params: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the discretized motion model for the given vehicle as well as its
    Jacobian.

    Args:
        u (np.ndarray):
            Odometry / control input for the time interval dt.

        dt (float):
            Time step duration between consecutive time steps x_t and x_{t+1}
            (in seconds).

        ekf_state (Dict[str, any]):
            Current EKF state (x, y, phi) of the vehicle at time t.

        vehicle_params (Dict[str, float]):
            Vehicle-specific motion parameters / kinematic constants.

    Returns:
        motion (np.ndarray):
            A 3x1 vector corresponding to motion x_{t+1} - x_t given the
            odometry u.

        G (np.ndarray):
            The 3x3 Jacobian of f with respect to the vehicle state
            (x, y, phi).
    """
    phi = ekf_state["x"][2].copy()

    # Control informations
    v_e = u[0].copy()  # measured speed
    alpha = u[1].copy()  # steering angle

    # Bicycle (Ackermann) kinematic model parameters used in the motion model.
    H = vehicle_params["H"]  # Height-related parameter
    L = vehicle_params["L"]  # Distance between front and rear axle

    # forward/back and left/right offset values between state reference point
    # and the vehicle reference point
    a = vehicle_params["a"]
    b = vehicle_params["b"]

    # Speed correction, lever-arm correction due to height
    # Adjust the measured speed based on turning curvature
    # If the sensor measuring speed is at height H, then when the car turns,
    # a point above the ground has a slightly different motion
    # than a point on the ground
    v_c = (v_e) / (1 - np.tan(alpha) * (H / L))

    x_bar = dt * (
        v_c * np.cos(phi)
        - ((v_c / L) * np.tan(alpha) * (a * np.sin(phi) + b * np.cos(phi)))
    )
    y_bar = dt * (
        v_c * np.sin(phi)
        + ((v_c / L) * np.tan(alpha) * (a * np.cos(phi) - b * np.sin(phi)))
    )
    phi_bar = dt * (v_c / L) * np.tan(alpha)

    # clamp the angle to make it stay between -180 and 180
    phi_bar = slam_utils.clamp_angle(phi_bar)
    motion = np.array([[x_bar], [y_bar], [phi_bar]])

    # Derivatives of x and y pose information w.r.t phi value
    der_x_phi = (
        -dt
        * v_c
        * (
            np.sin(phi)
            + (1 / L) * np.tan(alpha) * (a * np.cos(phi) - b * np.sin(phi))
        )
    )
    der_y_phi = (
        dt
        * v_c
        * (
            np.cos(phi)
            - (1 / L) * np.tan(alpha) * (a * np.sin(phi) + b * np.cos(phi))
        )
    )

    G = np.array(
        [
            [1, 0, der_x_phi],
            [0, 1, der_y_phi],
            [0, 0, 1],
        ]
    )
    return motion, G


def odom_predict(
    u: np.ndarray,
    dt: float,
    ekf_state: Dict[str, Any],
    vehicle_params: Dict[str, float],
    sigmas: Dict[str, float],
) -> Dict[str, Any]:
    """
    Perform the propagation (prediction) step of the EKF filter given an
    odometry measurement u and time step dt where u = (v_e, alpha) as shown
    in the vehicle/motion model.

    Args:
        u (np.ndarray):
            Odometry / control input for the time interval dt.

        dt (float):
            Time step duration between consecutive time steps x_t and x_{t+1}
            (in seconds).

        ekf_state (Dict[str, Any]):
            Current EKF state (x, y, phi) of the vehicle at time t.

        vehicle_params (Dict[str, Any]):
            Vehicle-specific motion parameters / kinematic constants.

        sigmas (Dict[str, float]):
            Noise standard deviations used by the EKF. Expected keys:
                - "xy" (m): motion noise in x/y for prediction
                - "phi" (rad): motion noise in heading for prediction
                - "gps" (m): GPS position measurement noise
                - "range" (m): landmark range measurement noise
                - "bearing" (rad): landmark bearing measurement noise

    Returns:
        ekf_state (Dict[str, Any]):
            Updated EKF state dictionary after applying the motion model
            prediction step, with the propagated mean state ("x") and
            covariance ("P").
    """
    # Transform mean state vector into column vector (nx1)
    state_t = ekf_state["x"].copy()
    state_t = np.reshape(state_t, (state_t.shape[0], 1))

    cov_t = ekf_state["P"].copy()
    dim = state_t.shape[0] - 3  # Get the dim of the landmarks (n - 3)

    # Create a filtering matrix to extract the pose information from
    # the full state (ekf_state)
    F_x = np.hstack((np.eye(3), np.zeros((3, dim))))

    motion, G = motion_model(u, dt, ekf_state, vehicle_params)
    new_motion = state_t + F_x.T @ motion  # Motion update

    # Convert motion matrix (n x 1) back to (n,)
    new_motion = np.reshape(new_motion, (new_motion.shape[0],))

    # Build odometry noise covariance matrix
    R_t = np.zeros((3, 3))
    R_t[0, 0] = sigmas["xy"] ** 2
    R_t[1, 1] = sigmas["xy"] ** 2
    R_t[2, 2] = sigmas["phi"] ** 2

    # Build full-state jacobian matrix below.
    # The cross-blocks (top-right and bottom-left) of the Jacobian are
    # zeros because robot motion does not depend on landmark positions,
    # and landmarks are static during prediction.
    # Bottom-right block is an identity matrix because the derivations of
    # landmark-to-landmark correlations stay the same.
    G_t1 = np.hstack((G, np.zeros((3, dim))))
    G_t2 = np.hstack((np.zeros((dim, 3)), np.eye(dim)))
    G = np.vstack((G_t1, G_t2))

    # Reference: https://github.com/ramanans1/EKF-SLAM/blob/d586ff6a21344bd990d4ec1d8f72e028067adee0/slam.py#L60C1-L60C110
    # This step differs from (G @ cov_t @ G.T) + (V_t @ Q_t @ V_t.T).
    new_cov = (G @ cov_t @ G.T) + (F_x.T @ R_t @ F_x)  # Covariance update

    # Due to floating point rounding, cov. matrix might become slightly
    # non-symmetric.
    new_cov = slam_utils.make_symmetric(new_cov)
    ekf_state["x"] = new_motion
    ekf_state["P"] = new_cov

    return ekf_state


def gps_update(
    gps: np.ndarray,
    ekf_state: Dict[str, Any],
    sigmas: Dict[str, float],
) -> Dict[str, Any]:
    """
    Perform a measurement update of the EKF state given a GPS measurement
    (x,y). This is the correction step of EKF, specifically for a GPS
    measurement.

    Args:
        gps (np.ndarray):
            GPS measurement of the robot position. Expected shape (2,),
            ordered as [x_gps, y_gps].

        ekf_state (Dict[str, Any]):
            Current EKF(-SLAM) state dictionary containing:
                - "x": mean state vector (robot pose and landmarks)
                - "P": state covariance matrix

        sigmas (Dict[str, float]):
            Noise standard deviations used by the EKF. Expected keys:
                - "xy" (m): motion noise in x/y for prediction
                - "phi" (rad): motion noise in heading for prediction
                - "gps" (m): GPS position measurement noise
                - "range" (m): landmark range measurement noise
                - "bearing" (rad): landmark bearing measurement noise

    Returns:
        ekf_state (Dict[str, Any]):
            Updated EKF state dictionary after incorporating the GPS
            measurement, with updated mean ("x") and covariance ("P").
    """
    P = ekf_state["P"].copy()
    z = ekf_state["x"][:2].copy()
    z_bar = gps.copy()
    residual = np.transpose([z_bar - z])  # innovation calculation

    # Compute Jacobian matrix of measurement model, H
    dim = ekf_state["x"].shape[0] - 2
    H_1 = np.eye(2)
    H_2 = np.zeros((2, dim))
    H = np.hstack((H_1, H_2))

    # Compute GPS measurement noise covariance, R
    R = (sigmas["gps"] ** 2) * np.eye(2)

    # Compute residual (innovation) covariance, S
    S = H @ P @ H.T + R
    S_inv = slam_utils.invert_2x2_matrix(S)

    # Compute Mahalanobis distance
    d = residual.T @ S_inv @ residual

    # If measurement noise is Gaussian, the Mahalanobis distance should follow
    # a χ² distribution.
    # If the Mahalanobis distance is below the chi-square threshold, accept
    # the measurement and perform the EKF update.
    if d <= chi2.ppf(0.999, 2):
        K = P @ H.T @ S_inv

        # Update mean
        ekf_state["x"] = ekf_state["x"] + np.squeeze(K @ residual)
        ekf_state["x"][2] = slam_utils.clamp_angle(ekf_state["x"][2])

        # Update covariance
        P_temp = (np.eye(P.shape[0]) - K @ H) @ P
        ekf_state["P"] = slam_utils.make_symmetric(P_temp)

    return ekf_state


def laser_measurement_model(
    ekf_state: Dict[str, Any],
    landmark_id: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the measurement model for a (range,bearing) sensor observing the
    mapped landmark with id 'landmark_id' along with its jacobian.

    Args:
        ekf_state (Dict[str, Any]):
            Current EKF(-SLAM) state dictionary containing:
                - "x": mean state vector (robot pose and landmarks)
                - "P": state covariance matrix

        landmark_id (int):
            Index of the mapped landmark being observed. The landmark is
            assumed to be stored in the state vector consecutively as
            (m_ix, m_iy), so its coordinates can be accessed at indices
            3 + 2*landmark_id and 4 + 2*landmark_id.

    Returns:
        z_hat (np.ndarray):
            2x1 predicted measurement vector:
                [r_hat, bearing_hat]^T

        H (np.ndarray):
            Full measurement Jacobian with respect to the complete EKF-SLAM
            state. For a state containing m landmarks (state dimension 3 + 2m),
            this is a 2 x (3 + 2m) matrix. Only the columns corresponding to
            the robot pose (x, y, phi) and the selected landmark (m_ix, m_iy)
            are non-zero.
    """
    temp_state = ekf_state["x"].copy()
    temp_state[2] = slam_utils.clamp_angle(temp_state[2])
    dim = temp_state.shape[0]

    m_x = temp_state[3 + 2 * landmark_id]
    m_y = temp_state[4 + 2 * landmark_id]

    robot_x, robot_y, robot_phi = (
        temp_state[0],
        temp_state[1],
        temp_state[2],
    )

    # Compute range and bearing measurement model
    z_range = np.sqrt((m_x - robot_x) ** 2 + (m_y - robot_y) ** 2)
    z_bearing = slam_utils.clamp_angle(
        np.arctan2(m_y - robot_y, m_x - robot_x) - robot_phi
    )
    z_hat = np.array([[z_range], [z_bearing]])

    # Compute H, Jacobian of the landmark measurement model for a single
    # landmark and robot pose.
    delta_x = m_x - robot_x
    delta_y = m_y - robot_y
    q = delta_x**2 + delta_y**2
    sqrt_q = np.sqrt(q)
    H_1 = np.array(
        [
            -sqrt_q * delta_x,
            -sqrt_q * delta_y,
            0,
            sqrt_q * delta_x,
            sqrt_q * delta_y,
        ]
    )
    H_2 = np.array([delta_y, -delta_x, -q, -delta_y, delta_x])
    H = np.vstack((H_1, H_2)) / q

    # F_x is a selection/embedding matrix for EKF-SLAM.
    # A measurement to landmark i depends only on the 5 variables
    # [x, y, phi, m_ix, m_iy], but the full SLAM state is
    # [x, y, phi, m1x, m1y, ..., mNx, mNy] (size 3+2N).
    # F_x selects those 5 relevant entries (and their columns) from the full
    # state, so we can compute the small 2x5 Jacobian h and expand it into
    # the full 2x(3+2N) measurement Jacobian via H = h @ F_x (all other
    # landmark columns become zero).
    Fx = np.zeros((5, dim))
    Fx[:3, :3] = np.eye(3)
    Fx[3, 3 + 2 * landmark_id] = 1
    Fx[4, 4 + 2 * landmark_id] = 1

    # Map the 2x5 local measurement Jacobian to the 2x(3+2N) full SLAM
    # Jacobian using the selection matrix F_x.
    H = H @ Fx

    return z_hat, H


def initialize_landmark(
    ekf_state: Dict[str, Any],
    tree: Tuple[float, float, float],
) -> Dict[str, Any]:
    """
    Initialize a newly observed landmark in the filter state, increasing its
    dimension by 2.

    Args:
        ekf_state (Dict[str, Any]):
            Current EKF(-SLAM) state dictionary containing:
                - "x": mean state vector (robot pose and landmarks)
                - "P": state covariance matrix

        tree (Tuple[float, float, float]):
            Landmark observation as [range, bearing] (meters, radians).

    Returns:
        ekf_state (Dict[str, Any]):
            Updated EKF state after adding the new landmark to the state vector
            and expanding the covariance matrix.
    """
    robot_x, robot_y, robot_phi = (
        ekf_state["x"][0],
        ekf_state["x"][1],
        ekf_state["x"][2],
    )
    m_r, m_b = tree[0], tree[1]

    # Compute landmark pose using the inverse measurement function (h^-1(z))
    m_x = robot_x + m_r * np.cos(robot_phi + m_b)
    m_y = robot_y + m_r * np.sin(robot_phi + m_b)
    ekf_state["x"] = np.hstack((ekf_state["x"], m_x, m_y))

    # Expand the covariance matrix to include the new landmark (m_x, m_y):
    # add two zero rows and two zero columns (initially no correlation with
    # existing states),
    # then set large diagonal entries to represent high initial uncertainty
    # for the landmark.
    temp_p = ekf_state["P"].copy()
    temp_p = np.vstack(
        (
            temp_p,
            np.zeros((1, temp_p.shape[1])),
            np.zeros((1, temp_p.shape[1])),
        )
    )
    temp_p = np.hstack(
        (
            temp_p,
            np.zeros((temp_p.shape[0], 1)),
            np.zeros((temp_p.shape[0], 1)),
        )
    )
    temp_p[-1, -1] = 1000
    temp_p[-2, -2] = 1000

    ekf_state["P"] = temp_p
    ekf_state["num_landmarks"] += 1
    return ekf_state


def compute_data_association(
    ekf_state: Dict[str, Any],
    measurements: List[Tuple[float, float, float]],
    sigmas: Dict[str, float],
) -> List[int]:
    """
    Computes measurement data association.

    Given a robot and map state and a set of (range,bearing) measurements,
    this function should compute a good data association, or a mapping from
    measurements to landmarks.

    Args:
        ekf_state (Dict[str, Any]):
            Current EKF(-SLAM) state dictionary containing:
                - "x": mean state vector (robot pose and landmarks)
                - "P": state covariance matrix

        measurements (List[Tuple[float, float, float]]):
            Tree measurements as (range, bearing, diameter) tuples as
            (meters, radians, meters).

        sigmas (Dict[str, float]):
            Noise standard deviations used by the EKF. Expected keys:
                - "xy" (m): motion noise in x/y for prediction
                - "phi" (rad): motion noise in heading for prediction
                - "gps" (m): GPS position measurement noise
                - "range" (m): landmark range measurement noise
                - "bearing" (rad): landmark bearing measurement noise

    Returns:
        assoc (List[int]):
            - assoc[i] == j if measurement i is determined to be an observation
                of landmark j,
            - assoc[i] == -1 if measurement i is determined to be a new,
                previously unseen landmark, or,
            - assoc[i] == -2 if measurement i is too ambiguous to use and
                should be discarded.
    """
    if ekf_state["num_landmarks"] == 0:
        return [-1 for _ in range(len(measurements))]

    n_landmarks = ekf_state["num_landmarks"]
    n_measurements = len(measurements)

    # Compute noise covariance
    R = np.array([[sigmas["range"] ** 2, 0], [0, sigmas["bearing"] ** 2]])

    # Compute cost matrix, storing Mahalanobis distances between each
    # measurement and each mapped landmark.
    M = np.zeros((n_measurements, n_landmarks))

    alpha = chi2.ppf(0.95, 2)
    beta = chi2.ppf(0.99, 2)

    # Cost matrix block for assigning measurements to potential new landmarks
    # (dummy matches), using a constant chi-square gating cost.
    Alpha = alpha * np.ones((n_measurements, n_measurements))

    for landmark_id in range(n_landmarks):
        z_hat, H = laser_measurement_model(ekf_state, landmark_id)
        S = (H @ ekf_state["P"] @ H.T) + R
        S_inv = slam_utils.invert_2x2_matrix(S)
        for scan_id in range(n_measurements):
            z_scan = measurements[scan_id][:2]
            # residual = z_scan - np.squeeze(z_hat)
            residual = np.array(z_scan).reshape(2, 1) - z_hat
            residual[1, 0] = slam_utils.clamp_angle(residual[1, 0])
            d = (residual.T @ S_inv @ residual)[0, 0]  # Mahalanobis distance
            M[scan_id][landmark_id] = d

    # M_new size: (# of measurements x (# landmarks + # measurements))
    M_new = np.hstack((M, Alpha))

    # pairs is composed of (measurement, landmark).
    pairs = slam_utils.solve_cost_matrix_heuristic(M_new)
    pairs.sort()

    # If the pair is a new landmark, assign it to -1 for initialization
    pairs = list(
        map(
            lambda x: (x[0], -1) if x[1] >= n_landmarks else (x[0], x[1]),
            pairs,
        )
    )

    # Drop the measurement values, i.e. assoc[i] = j indicates
    # measurement i is associated with landmark j.
    assoc = list(map(lambda x: x[1], pairs))

    # If a measurement was assigned as "new landmark" (-1) but still has a
    # plausible match to an existing landmark (Mahalanobis cost < beta
    # (chi2.ppf(0.99, 2))), treat it as ambiguous and discard it (-2).
    for i in range(len(assoc)):
        if assoc[i] == -1:
            for j in range(M.shape[1]):
                if M[i, j] < beta:
                    assoc[i] = -2
                    break

    return assoc


def laser_update(
    trees: List[Tuple[float, float, float]],
    assoc: List[int],
    ekf_state: Dict[str, Any],
    sigmas: Dict[str, float],
) -> Dict[str, Any]:
    """
    Performs a measurement update of the EKF state given a set of tree
    measurements. This is the EKF correction step for landmark observations.
    The diameter component of the measurement can be discarded.

    Args:
        trees (List[Tuple[float, float, float]]):
            Tree detections as (range, bearing, diameter) tuples.

        assoc (List[int]):
            Data association for each tree: landmark id, -1 for new landmark,
            -2 for ambiguous (discard).

        ekf_state (Dict[str, Any]):
            Current EKF(-SLAM) state dictionary containing:
                - "x": mean state vector (robot pose and landmarks)
                - "P": state covariance matrix

        sigmas (Dict[str, float]):
            Noise standard deviations used by the EKF. Expected keys:
                - "xy" (m): motion noise in x/y for prediction
                - "phi" (rad): motion noise in heading for prediction
                - "gps" (m): GPS position measurement noise
                - "range" (m): landmark range measurement noise
                - "bearing" (rad): landmark bearing measurement noise

    Returns:
        ekf_state (Dict[str, Any]):
            Updated EKF state after processing all tree detections, including
            initializing new landmarks and applying EKF updates to matched
            ones. Contains the updated mean state vector ("x") and covariance
            ("P").
    """
    for i in range(len(trees)):
        j = assoc[i]  # Measurement i is associated with landmark j

        if j == -1:  # New landmark
            tree = trees[i]
            ekf_state = initialize_landmark(ekf_state, tree)

            # Get last idx (N - 1) from state vector (3 + 2N)
            j = int(len(ekf_state["x"]) / 2) - 2
        elif j == -2:  # Ambiguous landmark
            continue

        # Compute residual
        z = np.zeros((2, 1))
        z[0, 0] = trees[i][0]
        z[1, 0] = trees[i][1]
        z_hat, H = laser_measurement_model(ekf_state, j)
        residual = z - z_hat
        residual[1, 0] = slam_utils.clamp_angle(residual[1, 0])

        # --- AEKF: START OF DYNAMIC R MATRIX CALCULATION ---
        R_static = np.array([[sigmas["range"] ** 2, 0], [0, sigmas["bearing"] ** 2]])
        R = R_static 
        
        if "window" in ekf_state:
            ekf_state["window"].add_innovation(residual.flatten())
            
            if ekf_state["window"].is_full():
                window_data = ekf_state["window"].get_recent_innovations()
                R = calculate_dynamic_R(window_data, H, ekf_state["P"], R_static)
        # --- AEKF: END ---

        # Compute residual covariance and Kalman gain
        S = H @ ekf_state["P"] @ H.T + R
        S_inv = slam_utils.invert_2x2_matrix(S)
        K = ekf_state["P"] @ H.T @ S_inv

        # Update state
        # np.squeeze converts (n,1) update to (n,) to match state shape
        temp_state = ekf_state["x"] + np.squeeze(K @ residual)
        temp_state[2] = slam_utils.clamp_angle(temp_state[2])
        ekf_state["x"] = temp_state

        # Update covariance
        temp_p = (np.eye(ekf_state["P"].shape[0]) - K @ H) @ ekf_state["P"]
        temp_p = slam_utils.make_symmetric(temp_p)
        ekf_state["P"] = temp_p

    return ekf_state


if __name__ == "__main__":
    main()