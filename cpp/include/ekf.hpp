
#pragma once

#include <Eigen/Dense>

class QuadrotorEKF {
public:
    using Vector12 = Eigen::Matrix<double, 12, 1>;
    using Vector6  = Eigen::Matrix<double, 6, 1>;

    using Matrix12 = Eigen::Matrix<double, 12, 12>;
    using Matrix6  = Eigen::Matrix<double, 6, 6>;
    using Matrix6x12 = Eigen::Matrix<double, 6, 12>;
    using Matrix12x6 = Eigen::Matrix<double, 12, 6>;

    QuadrotorEKF(
        const Vector12& x0,
        const Matrix12& P0,
        const Matrix12& Q,
        const Matrix6& R
    );

    void predict(
        const Vector12& x_pred,
        const Matrix12& F
    );

    void update(const Vector6& z);

    const Vector12& state() const { return x_; }
    const Matrix12& covariance() const { return P_; }

private:
    Vector12 x_;
    Matrix12 P_;
    Matrix12 Q_;
    Matrix6 R_;
    Matrix6x12 H_;
};
