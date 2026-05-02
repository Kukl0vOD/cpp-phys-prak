#include "solver.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

Solver::Solver(double x_l, double x_r, double eps, double alpha)
    : x_l_(x_l),
      x_r_(x_r),
      eps_(eps),
      alpha_(alpha)
{
    analytical_ = [](double x)
    {
        return 2.0 * std::exp(std::cos(x) - 1.0);
    };

    analytical_derivative_ = [](double x)
    {
        return -2.0 * std::sin(x) * std::exp(std::cos(x) - 1.0);
    };

    c_l_ = analytical_derivative_(x_l_);
    c_r_ = analytical_(x_r_);

    linear_ = [this](double x)
    {
        return c_l_ * (x - x_r_) + c_r_;
    };

    initial_ = [this](double x)
    {
        return (1.0 - alpha_) * analytical_(x) + alpha_ * linear_(x);
    };
}

Eigen::VectorXd Solver::solveTridiagonal(const Eigen::VectorXd& q,
                                          const Eigen::VectorXd& p,
                                          const Eigen::VectorXd& phi,
                                          double v_left,
                                          double v_right) const
{
    const int n = static_cast<int>(q.size());
    if (n < 3)
    {
        throw std::invalid_argument("Grid must contain at least 3 points");
    }
    if (p.size() != n || phi.size() != n)
    {
        throw std::invalid_argument("q, p and phi must have the same size");
    }

    const double h = (x_r_ - x_l_) / static_cast<double>(n - 1);
    const double h2 = h * h;

    Eigen::VectorXd lower = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd diagonal = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd upper = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n);

    diagonal[0] = 1.0;
    rhs[0] = v_left;

    for (int i = 1; i < n - 1; ++i)
    {
        lower[i] = 1.0 / h2 + q[i] / (2.0 * h);
        diagonal[i] = -2.0 / h2 - p[i];
        upper[i] = 1.0 / h2 - q[i] / (2.0 * h);
        rhs[i] = phi[i];
    }

    diagonal[n - 1] = 1.0;
    rhs[n - 1] = v_right;

    return solvePreparedTridiagonal(lower, diagonal, upper, rhs);
}

double Solver::lagrangeInterpolate(const Eigen::VectorXd& x,
                                    const Eigen::VectorXd& y,
                                    double x_target,
                                    int stencil_size) const
{
    const int n = static_cast<int>(x.size());
    if (n != y.size())
    {
        throw std::invalid_argument("x and y must have the same size");
    }
    if (stencil_size < 2)
    {
        throw std::invalid_argument("Lagrange stencil size must be at least 2");
    }
    if (n < stencil_size)
    {
        throw std::invalid_argument("Grid is too small for the requested Lagrange stencil");
    }

    const int right = static_cast<int>(std::lower_bound(x.data(), x.data() + n, x_target) - x.data());
    const int first = std::clamp(right - stencil_size / 2, 0, n - stencil_size);

    double result = 0.0;
    for (int i = first; i < first + stencil_size; ++i)
    {
        double basis = 1.0;
        for (int j = first; j < first + stencil_size; ++j)
        {
            if (i != j)
            {
                basis *= (x_target - x[j]) / (x[i] - x[j]);
            }
        }
        result += y[i] * basis;
    }

    return result;
}

Eigen::VectorXd Solver::interpolateToGrid(const Eigen::VectorXd& x_coarse,
                                            const Eigen::VectorXd& y_coarse,
                                            const Eigen::VectorXd& x_fine,
                                            int stencil_size) const
{
    Eigen::VectorXd y_fine(x_fine.size());
    for (int i = 0; i < x_fine.size(); ++i)
    {
        y_fine[i] = lagrangeInterpolate(x_coarse, y_coarse, x_fine[i], stencil_size);
    }
    return y_fine;
}

Eigen::VectorXd Solver::makeHalfShiftedGrid(int intervals) const
{
    if (intervals < 2)
    {
        throw std::invalid_argument("Half-shifted grid requires at least 2 intervals");
    }

    const double h = (x_r_ - x_l_) / (static_cast<double>(intervals) - 0.5);

    Eigen::VectorXd x(intervals + 1);
    for (int i = 0; i <= intervals; ++i)
    {
        x[i] = x_l_ + i * h;
    }

    return x;
}

double Solver::analyticalValue(double x) const
{
    return analytical_(x);
}

double Solver::linearValue(double x) const
{
    return linear_(x);
}

double Solver::initialValue(double x) const
{
    return initial_(x);
}

double Solver::xLeft() const
{
    return x_l_;
}

double Solver::xRight() const
{
    return x_r_;
}

double Solver::epsilon() const
{
    return eps_;
}

Solver::NewtonResult Solver::solveNewton(int initial_intervals,
                                          int max_intervals,
                                          int max_iterations) const
{
    if (initial_intervals < 4)
    {
        throw std::invalid_argument("Newton solver requires at least 4 intervals");
    }
    if (max_intervals < initial_intervals)
    {
        throw std::invalid_argument("max_intervals must be greater than or equal to initial_intervals");
    }

    NewtonResult result;
    result.alpha = alpha_;
    result.x = makeHalfShiftedGrid(initial_intervals);
    result.y.resize(result.x.size());

    for (int i = 0; i < result.x.size(); ++i)
    {
        result.y[i] = initial_(result.x[i]);
    }

    for (int iteration = 1; iteration <= max_iterations; ++iteration)
    {
        Eigen::VectorXd accepted_x;
        Eigen::VectorXd accepted_y;
        Eigen::VectorXd accepted_correction;
        Eigen::VectorXd previous_x;
        Eigen::VectorXd previous_correction;

        double previous_delta = std::numeric_limits<double>::quiet_NaN();
        double correction_norm = std::numeric_limits<double>::infinity();
        bool mesh_converged = false;

        const int first_intervals = initial_intervals >= 8 ? initial_intervals / 2 : initial_intervals;
        for (int intervals = first_intervals; intervals <= max_intervals; intervals *= 2)
        {
            const Eigen::VectorXd x = makeHalfShiftedGrid(intervals);
            const Eigen::VectorXd y = interpolateToGrid(result.x, result.y, x);
            const Eigen::VectorXd correction = solveNewtonCorrection(x, y);
            correction_norm = correction.cwiseAbs().maxCoeff();

            double delta = std::numeric_limits<double>::infinity();
            double order = 0.0;

            if (previous_correction.size() != 0)
            {
                const Eigen::VectorXd previous_on_current_grid =
                    interpolateToGrid(previous_x, previous_correction, x);
                delta = (correction - previous_on_current_grid).cwiseAbs().maxCoeff();

                if (std::isfinite(previous_delta) && previous_delta > 0.0 && delta > 0.0)
                {
                    order = std::log(previous_delta / delta) / std::log(2.0);
                }

                mesh_converged = delta < eps_ / 2.0;
            }

            if (previous_correction.size() != 0 && intervals >= initial_intervals)
            {
                result.history.push_back({
                    iteration,
                    meshNumber(intervals),
                    intervals,
                    delta,
                    eps_ / 2.0,
                    order,
                    correction_norm,
                    x,
                    correction
                });
            }

            accepted_x = x;
            accepted_y = y;
            accepted_correction = correction;

            if (mesh_converged)
            {
                break;
            }

            previous_x = x;
            previous_correction = correction;
            previous_delta = delta;
        }

        result.x = accepted_x;
        result.y = accepted_y + accepted_correction;

        result.iterations = iteration;
        result.correction_norm = correction_norm;
        result.error_norm = computeErrorNorm(result.x, result.y);
        result.solutions.push_back({
            iteration,
            result.x,
            result.y,
            result.correction_norm,
            result.error_norm
        });

        if (mesh_converged && result.correction_norm < eps_ / 2.0)
        {
            result.converged = true;
            break;
        }
    }

    return result;
}

int Solver::meshNumber(int intervals)
{
    int mesh = 0;
    while (intervals > 16)
    {
        intervals /= 2;
        ++mesh;
    }
    return mesh;
}

Eigen::VectorXd Solver::solvePreparedTridiagonal(const Eigen::VectorXd& lower,
                                                   const Eigen::VectorXd& diagonal,
                                                   const Eigen::VectorXd& upper,
                                                   const Eigen::VectorXd& rhs) const
{
    const int n = static_cast<int>(diagonal.size());
    if (lower.size() != n || upper.size() != n || rhs.size() != n)
    {
        throw std::invalid_argument("Tridiagonal vectors must have the same size");
    }

    Eigen::VectorXd alpha = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd beta = Eigen::VectorXd::Zero(n);

    if (std::abs(diagonal[0]) < 1e-14)
    {
        throw std::runtime_error("Zero pivot in tridiagonal solver");
    }

    alpha[0] = -upper[0] / diagonal[0];
    beta[0] = rhs[0] / diagonal[0];

    for (int i = 1; i < n; ++i)
    {
        const double denominator = diagonal[i] + lower[i] * alpha[i - 1];
        if (std::abs(denominator) < 1e-14)
        {
            throw std::runtime_error("Zero pivot in tridiagonal solver");
        }

        alpha[i] = (i == n - 1) ? 0.0 : -upper[i] / denominator;
        beta[i] = (rhs[i] - lower[i] * beta[i - 1]) / denominator;
    }

    Eigen::VectorXd solution(n);
    solution[n - 1] = beta[n - 1];
    for (int i = n - 2; i >= 0; --i)
    {
        solution[i] = alpha[i] * solution[i + 1] + beta[i];
    }

    return solution;
}

Eigen::VectorXd Solver::solveNewtonCorrection(const Eigen::VectorXd& x,
                                                const Eigen::VectorXd& y) const
{
    const int n = static_cast<int>(x.size());
    const double h = x[1] - x[0];
    const double h2 = h * h;

    Eigen::VectorXd q = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd p = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd phi = Eigen::VectorXd::Zero(n);

    for (int i = 1; i < n - 1; ++i)
    {
        const double y_prime = (y[i + 1] - y[i - 1]) / (2.0 * h);
        const double y_second = (y[i + 1] - 2.0 * y[i] + y[i - 1]) / h2;
        const double f = y_prime * y_prime / y[i] - std::cos(x[i]) * y[i];

        q[i] = 2.0 * y_prime / y[i];
        p[i] = -y_prime * y_prime / (y[i] * y[i]) - std::cos(x[i]);
        phi[i] = f - y_second;
    }

    Eigen::VectorXd lower = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd diagonal = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd upper = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n);

    const double y_prime_left = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * h);
    const double left_boundary_residual = c_l_ - y_prime_left;

    const double a1 = 1.0 / h2 + q[1] / (2.0 * h);
    const double b1 = -2.0 / h2 - p[1];
    const double c1 = 1.0 / h2 - q[1] / (2.0 * h);

    diagonal[0] = a1 - 3.0 * c1;
    upper[0] = b1 + 4.0 * c1;
    rhs[0] = phi[1] + 2.0 * h * left_boundary_residual * c1;

    for (int i = 1; i < n - 1; ++i)
    {
        lower[i] = 1.0 / h2 + q[i] / (2.0 * h);
        diagonal[i] = -2.0 / h2 - p[i];
        upper[i] = 1.0 / h2 - q[i] / (2.0 * h);
        rhs[i] = phi[i];
    }

    const double y_right = 0.5 * (y[n - 2] + y[n - 1]);
    lower[n - 1] = 0.5;
    diagonal[n - 1] = 0.5;
    rhs[n - 1] = c_r_ - y_right;

    return solvePreparedTridiagonal(lower, diagonal, upper, rhs);
}

double Solver::computeErrorNorm(const Eigen::VectorXd& x, const Eigen::VectorXd& y) const
{
    double norm = 0.0;
    for (int i = 0; i < x.size(); ++i)
    {
        if (x[i] <= x_r_)
        {
            norm = (std::max)(norm, std::abs(y[i] - analytical_(x[i])));
        }
    }

    const double y_right = 0.5 * (y[y.size() - 2] + y[y.size() - 1]);
    norm = (std::max)(norm, std::abs(y_right - analytical_(x_r_)));
    return norm;
}

void printSolutionResult(const Solver::NewtonResult& result)
{
    std::cout << std::scientific << std::setprecision(2);

    int previous_iteration = 0;
    for (const auto& item : result.history)
    {
        std::cout << "iter=" << item.iteration
                  << " mesh=" << item.mesh
                  << " M=" << std::setw(4) << item.intervals
                  << " err=" << item.error
                  << " eps/2=" << item.half_eps
                  << " order=" << std::fixed << std::setprecision(3) << item.order
                  << std::scientific << std::setprecision(2)
                  << '\n';

        const bool last_in_iteration = (&item == &result.history.back()) ||
            ((&item + 1)->iteration != item.iteration);

        if (last_in_iteration && previous_iteration != item.iteration)
        {
            std::cout << std::defaultfloat << std::setprecision(8)
                      << "For Newtonian iteration " << item.iteration
                      << " norm of residual ||v|| = " << item.correction_norm
                      << '\n'
                      << std::scientific << std::setprecision(2);
            previous_iteration = item.iteration;
        }
    }

    if (result.converged)
    {
        std::cout << std::defaultfloat << std::setprecision(8)
                  << "Newtonian iterations have SUCESSFULLY finished for alpha = "
                  << result.alpha << '\n';
    }
    else
    {
        std::cout << std::defaultfloat << std::setprecision(8)
                  << "Newtonian iterations have NOT converged for alpha = "
                  << result.alpha << '\n';
    }
}

void printAlphaConvergenceBounds(double x_l,
                                  double x_r,
                                  double eps,
                                  int initial_intervals,
                                  int max_intervals,
                                  int max_iterations,
                                  double alpha_step,
                                  double max_abs_alpha)
{
    if (alpha_step <= 0.0)
    {
        throw std::invalid_argument("alpha_step must be positive");
    }
    if (max_abs_alpha <= 0.0)
    {
        throw std::invalid_argument("max_abs_alpha must be positive");
    }

    auto converges = [&](double alpha_value)
    {
        Solver solver(x_l, x_r, eps, alpha_value);
        return solver.solveNewton(initial_intervals, max_intervals, max_iterations).converged;
    };

    if (!converges(0.0))
    {
        std::cout << "Alpha convergence bounds were not found: alpha = 0 does not converge\n";
        return;
    }

    auto find_bound = [&](double direction)
    {
        double last_converged_alpha = 0.0;

        for (double alpha_value = direction * alpha_step;
             std::abs(alpha_value) <= max_abs_alpha;
             alpha_value += direction * alpha_step)
        {
            if (!converges(alpha_value))
            {
                break;
            }
            last_converged_alpha = alpha_value;
        }

        return last_converged_alpha;
    };

    const double alpha_left = find_bound(-1.0);
    const double alpha_right = find_bound(1.0);

    std::cout << std::fixed << std::setprecision(2)
              << "Alpha convergence bounds: ["
              << alpha_left << ", " << alpha_right << "]\n";
}
