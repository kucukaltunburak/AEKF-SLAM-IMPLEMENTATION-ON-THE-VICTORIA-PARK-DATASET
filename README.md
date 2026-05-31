# AEKF-SLAM: Adaptive Extended Kalman Filter for SLAM

This repository contains the Python implementation of the **Adaptive Extended Kalman Filter (AEKF)** for Simultaneous Localization and Mapping (SLAM), evaluated on the industry-standard **Victoria Park Dataset**. 

This project was developed as a Graduation Thesis for the Computer Engineering Department at Çukurova University.

## 📌 Project Overview

Standard EKF-SLAM applications often suffer from filter divergence in unstructured terrains due to their reliance on static measurement noise covariance matrices. This project introduces an Adaptive EKF (AEKF) framework that mitigates error accumulation over extended periods. 

By utilizing a First-In-First-Out (FIFO) sliding window mechanism to monitor the innovation sequence, the measurement noise covariance matrix ($R_k$) is dynamically updated in real-time. 

### Key Features
* **Innovation-Based Adaptation:** Dynamically computes the empirical covariance of recent observation errors.
* **FIFO Innovation Window:** Memory-efficient queue (`collections.deque`) to store recent residuals.
* **Numerical Safety Gates:** Enforces positive-definite properties on matrices to prevent filter destruction.
* **Exponential Smoothing:** Mitigates high-frequency numerical chatter by blending dynamic calculations with a reliable baseline noise floor.

## ⚖️ Academic Acknowledgment

The baseline standard EKF-SLAM architecture utilized as the foundation for this study was provided by the project supervisor as part of preliminary departmental resources. **The proposed adaptive framework (AEKF layers, dynamic $R_k$ calculation, and innovation window logic) was entirely developed and integrated onto this baseline architecture.**

## 🛠️ Installation & Requirements

The project is written in Python 3.x. Ensure you have the following dependencies installed:

```bash
pip install numpy scipy matplotlib
