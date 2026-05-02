#include "plots.h"

#include <matplot/matplot.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

namespace
{
double positiveForLog(double value)
{
    return (std::max)(std::abs(value), 1e-300);
}

std::vector<double> eigenToStd(const Eigen::VectorXd& values)
{
    return {values.data(), values.data() + values.size()};
}

void makeReferenceCurves(const Solver& solver,
                         int samples,
                         std::vector<double>& x,
                         std::vector<double>& y_analytical,
                         std::vector<double>& y_initial,
                         std::vector<double>& y_linear)
{
    x.clear();
    y_analytical.clear();
    y_initial.clear();
    y_linear.clear();

    x.reserve(samples);
    y_analytical.reserve(samples);
    y_initial.reserve(samples);
    y_linear.reserve(samples);

    for (int i = 0; i < samples; ++i)
    {
        const double t = static_cast<double>(i) / (samples - 1);
        const double x_i = solver.xLeft() + (solver.xRight() - solver.xLeft()) * t;
        x.push_back(x_i);
        y_analytical.push_back(solver.analyticalValue(x_i));
        y_initial.push_back(solver.initialValue(x_i));
        y_linear.push_back(solver.linearValue(x_i));
    }
}

void makeVisibleSolution(const Solver& solver,
                         const Eigen::VectorXd& x,
                         const Eigen::VectorXd& y,
                         std::vector<double>& x_visible,
                         std::vector<double>& y_visible)
{
    x_visible.clear();
    y_visible.clear();

    for (int i = 0; i < x.size(); ++i)
    {
        if (x[i] <= solver.xRight())
        {
            x_visible.push_back(x[i]);
            y_visible.push_back(y[i]);
        }
    }

    if (x.size() >= 2)
    {
        x_visible.push_back(solver.xRight());
        y_visible.push_back(0.5 * (y[y.size() - 2] + y[y.size() - 1]));
    }
}

void plotLastNewtonCorrections(const Solver::NewtonResult& result)
{
    using namespace matplot;

    if (result.history.empty())
    {
        return;
    }

    const int last_iteration = result.history.back().iteration;
    std::vector<std::string> legend_labels;

    figure();
    hold(on);
    for (const auto& item : result.history)
    {
        if (item.iteration != last_iteration)
        {
            continue;
        }

        plot(eigenToStd(item.x), eigenToStd(item.correction));
        legend_labels.push_back("M=" + std::to_string(item.intervals));
        legend(legend_labels);
    }
    hold(off);

    const auto& last = result.history.back();
    title("Correction: iter=" + std::to_string(last.iteration) +
          " mesh=" + std::to_string(last.mesh) +
          " M=" + std::to_string(last.intervals) +
          " delta=" + std::to_string(last.error));
    xlabel("x");
    ylabel("v");
    legend(legend_labels);
    grid(on);
}

void plotNewtonSolutions(const Solver& solver, const Solver::NewtonResult& result)
{
    using namespace matplot;

    std::vector<double> x_reference;
    std::vector<double> y_analytical;
    std::vector<double> y_initial;
    std::vector<double> y_linear;
    makeReferenceCurves(solver, 1000, x_reference, y_analytical, y_initial, y_linear);

    figure();
    plot(x_reference, y_analytical, "r--")->line_width(4);
    hold(on);
    plot(x_reference, y_initial, "g--")->line_width(3);
    plot(x_reference, y_linear, "k--");

    std::vector<std::string> legend_labels{"y_a", "y_{ini}", "y_{lin}"};
    for (const auto& solution : result.solutions)
    {
        std::vector<double> x_visible;
        std::vector<double> y_visible;
        makeVisibleSolution(solver, solution.x, solution.y, x_visible, y_visible);

        plot(x_visible, y_visible)->line_width(3);
        legend_labels.push_back("i=" + std::to_string(solution.iteration));
        legend(legend_labels);
    }
    hold(off);

    title("y(x): alpha=" + std::to_string(result.alpha) +
          " iter=" + std::to_string(result.iterations) +
          " ||v||=" + std::to_string(result.correction_norm));
    xlabel("x");
    ylabel("y");
    legend(legend_labels);
    grid(on);
}

void plotNewtonConvergence(const Solver& solver, const Solver::NewtonResult& result)
{
    using namespace matplot;

    std::vector<double> iterations;
    std::vector<double> errors;
    std::vector<double> corrections;

    for (const auto& solution : result.solutions)
    {
        iterations.push_back(static_cast<double>(solution.iteration));
        errors.push_back(std::log10(positiveForLog(solution.error_norm)));
        corrections.push_back(std::log10(positiveForLog(solution.correction_norm)));
    }

    std::vector<double> eps_line_x{0.0, static_cast<double>((std::max)(result.iterations, 1))};
    std::vector<double> eps_line_y{
        std::log10(solver.epsilon()),
        std::log10(solver.epsilon())
    };

    figure();
    plot(iterations, errors, "b.");
    hold(on);
    plot(iterations, corrections, "g.");
    plot(eps_line_x, eps_line_y, "k:");
    hold(off);

    title("Convergence: alpha=" + std::to_string(result.alpha) +
          " epsilon=" + std::to_string(solver.epsilon()));
    xlabel("iteration");
    ylabel("log_{10}(norm)");
    legend({"err", "correction", "eps"});
    grid(on);
}
} // namespace

void showSolutionPlots(const Solver& solver, const Solver::NewtonResult& result)
{
    plotLastNewtonCorrections(result);
    plotNewtonSolutions(solver, result);
    plotNewtonConvergence(solver, result);
    matplot::show();
}
