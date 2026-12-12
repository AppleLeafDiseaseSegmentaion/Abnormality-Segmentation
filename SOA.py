import time
import numpy as np

def SOA(X, obj_fun, LB, UB, tmax):
    """
    Sculptor Optimization Algorithm (SOA)

    Description:
        SOA optimizes the objective function using two phases:
        extensive exploration and precise exploitation.

    Parameters:
        X       : Initial population (N x D)
        obj_fun : Objective function to minimize
        LB      : Lower bounds
        UB      : Upper bounds
        tmax    : Maximum number of iterations

    Returns:
        F_best : Best fitness value
        curve  : Convergence curve
        X_best : Best solution
        ct     : Execution time
    """
    ct = time.time()
    X = np.asarray(X, dtype=float)
    N, D = X.shape
    LB = np.asarray(LB)
    UB = np.asarray(UB)

    Fit = np.array([obj_fun(X[i]) for i in range(N)])
    best_idx = np.argmin(Fit)
    X_best = X[best_idx].copy()
    F_best = Fit[best_idx]
    curve = np.zeros(tmax)

    for t in range(tmax):
        for i in range(N):

            # Phase 1: Extensive Changes (Exploration)
            X_P1 = np.zeros(D)
            for j in range(D):
                r = np.random.rand()
                I = np.random.randint(1, 3)
                X_P1[j] = X[i, j] + r * (X_best[j] - I * X[i, j])
            X_P1 = np.clip(X_P1, LB, UB)
            F_P1 = obj_fun(X_P1)

            if F_P1 <= Fit[i]:
                X[i] = X_P1.copy()
                Fit[i] = F_P1

            # Phase 2: Small Changes (Exploitation)
            X_P2 = ((tmax - (t + 1)) / tmax) * X[i] + ((t + 1) / tmax) * X_best
            X_P2 = np.clip(X_P2, LB, UB)
            F_P2 = obj_fun(X_P2)

            if F_P2 <= Fit[i]:
                X[i] = X_P2.copy()
                Fit[i] = F_P2

            # Update Global Best
            if Fit[i] < F_best:
                F_best = Fit[i]
                X_best = X[i].copy()

        curve[t] = F_best

    ct = time.time() - ct
    return F_best, curve, X_best, ct