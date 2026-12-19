
#include <iostream>
#include "ekf.hpp"

int main()
{
    using Vector12 = QuadrotorEKF::Vector12;
    using Vector6 = QuadrotorEKF::Vector6;
    using Matrix12 = QuadrotorEKF::Matrix12;
    using Matrix6 = QuadrotorEKF::Matrix6;

    // Initial state
    Vector12 x0 = Vector12::Zero();
    x0(2) = 9.5;

    // Covariance initialization
    Matrix12 P0 = Matrix12::Identity();

    Matrix12 Q = 0.001 * Matrix12::Identity();
    Matrix6 R = 0.09 * Matrix6::Identity();

    QuadrotorEKF ekf(x0, P0, Q, R);

    // Placeholder prediction:
    // identity transition and no state change
    Matrix12 F = Matrix12::Identity();
    Vector12 x_pred = x0;

    ekf.predict(x_pred, F);

    // Simulated GPS + gyro measurement
    Vector6 z = Vector6::Zero();
    z(2) = 10.0;

    ekf.update(z);

    std::cout << "Estimated altitude: "
              << ekf.state()(2) << " m\n";

    std::cout << "Altitude variance: "
              << ekf.covariance()(2, 2) << "\n";

    return 0;
}
