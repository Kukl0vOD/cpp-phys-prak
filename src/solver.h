#pragma once

#include <Eigen/Dense>

#include <functional>
#include <limits>
#include <vector>

class Solver
{
public:
    using Function = std::function<double(double)>;

    struct NewtonResult
    {
        struct IterationInfo
        {
            int iteration = 0;
            int mesh = 0;
            int intervals = 0;
            double error = 0.0;
            double half_eps = 0.0;
            double order = 0.0;
            double correction_norm = 0.0;
            Eigen::VectorXd x;
            Eigen::VectorXd correction;
        };

        struct SolutionInfo
        {
            int iteration = 0;
            Eigen::VectorXd x;
            Eigen::VectorXd y;
            double correction_norm = 0.0;
            double error_norm = 0.0;
        };

        Eigen::VectorXd x;
        Eigen::VectorXd y;
        std::vector<IterationInfo> history;
        std::vector<SolutionInfo> solutions;
        int iterations = 0;
        bool converged = false;
        double correction_norm = std::numeric_limits<double>::infinity();
        double error_norm = std::numeric_limits<double>::infinity();
        double alpha = 0.0;
    };

    Solver(double x_l = 0.0, double x_r = 10.0, double eps = 1e-4, double alpha = 0.0);

    Eigen::VectorXd solveTridiagonal(const Eigen::VectorXd& q,
                                      const Eigen::VectorXd& p,
                                      const Eigen::VectorXd& phi,
                                      double v_left,
                                      double v_right) const;

    double lagrangeInterpolate(const Eigen::VectorXd& x,
                                const Eigen::VectorXd& y,
                                double x_target,
                                int stencil_size = 4) const;

    Eigen::VectorXd interpolateToGrid(const Eigen::VectorXd& x_coarse,
                                        const Eigen::VectorXd& y_coarse,
                                        const Eigen::VectorXd& x_fine,
                                        int stencil_size = 4) const;

    Eigen::VectorXd makeHalfShiftedGrid(int intervals) const;

    double analyticalValue(double x) const;
    double linearValue(double x) const;
    double initialValue(double x) const;
    double xLeft() const;
    double xRight() const;
    double epsilon() const;

    NewtonResult solveNewton(int initial_intervals = 128,
                              int max_intervals = 8192,
                              int max_iterations = 10) const;

private:
    static int meshNumber(int intervals);

    Eigen::VectorXd solvePreparedTridiagonal(const Eigen::VectorXd& lower,
                                               const Eigen::VectorXd& diagonal,
                                               const Eigen::VectorXd& upper,
                                               const Eigen::VectorXd& rhs) const;

    Eigen::VectorXd solveNewtonCorrection(const Eigen::VectorXd& x,
                                            const Eigen::VectorXd& y) const;

    double computeErrorNorm(const Eigen::VectorXd& x, const Eigen::VectorXd& y) const;

    double x_l_;
    double x_r_;
    double eps_;
    double alpha_;
    double c_l_;
    double c_r_;

    Function analytical_;
    Function analytical_derivative_;
    Function linear_;
    Function initial_;
};

void printSolutionResult(const Solver::NewtonResult& result);

void printAlphaConvergenceBounds(double x_l = 0.0,
                                  double x_r = 10.0,
                                  double eps = 1e-4,
                                  int initial_intervals = 128,
                                  int max_intervals = 8192,
                                  int max_iterations = 10,
                                  double alpha_step = 0.01,
                                  double max_abs_alpha = 10.0);
