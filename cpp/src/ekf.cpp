
#include "ekf.hpp"

#include <cmath>

QuadrotorEKF::QuadrotorEKF(
    const Vector12& x0,
    const Matrix12& P0,
    const Matrix12& Q,
    const Matrix6& R
)
    : x_(x0), P_(P0), Q_(Q), R_(R)
{
    H_.setZero();

    // GPS position measurements
    H_.block<3, 3>(0, 0).setIdentity();

    // Gyroscope body-rate measurements
    H_.block<3, 3>(3, 9).setIdentity();
}


void QuadrotorEKF::predict(
    const Vector12& x_pred,
    const Matrix12& F
)
{
    x_ = x_pred;

    P_ = F * P_ * F.transpose() + Q_;

    P_ = 0.5 * (P_ + P_.transpose()).eval();
}


void QuadrotorEKF::update(const Vector6& z)
{
    // Predicted measurement
    Vector6 z_pred = H_ * x_;

    // Innovation
    Vector6 innovation = z - z_pred;

    // Innovation covariance
    Matrix6 S = H_ * P_ * H_.transpose() + R_;

    // Kalman gain: solve S * K^T = H * P
    Eigen::LDLT<Matrix6> solver(S);

    Matrix12x6 K =
        solver.solve(H_ * P_).transpose();

    // State correction
    x_ += K * innovation;

    // Joseph covariance update
    Matrix12 I = Matrix12::Identity();
    Matrix12 A = I - K * H_;

    P_ = A * P_ * A.transpose()
       + K * R_ * K.transpose();

    P_ = 0.5 * (P_ + P_.transpose()).eval();
}
