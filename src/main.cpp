#include "solver.h"
#include "plots.h"

int main()
{
    Solver solver(0.0, 10.0, 1.e-4, 0.25);
    auto solution = solver.solveNewton(128, 32'768, 10);

    printSolutionResult(solution);
    printAlphaConvergenceBounds(0.0, 10.0, 1.e-4, 128, 32'768);
    showSolutionPlots(solver, solution);

    return 0;
}
