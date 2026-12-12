
import time
import numpy as np


def PROPOSED(X, obj_fun, LB, UB, max_iter):

    ct = time.time()

    X = np.asarray(X, dtype=float)
    N, D = X.shape
    LB = np.asarray(LB, dtype=float)
    UB = np.asarray(UB, dtype=float)

    Fit = np.array([obj_fun(X[i]) for i in range(N)])

    best_idx = np.argmin(Fit)
    X_best = X[best_idx].copy()
    F_best = Fit[best_idx]

    curve = np.zeros(max_iter)
    R = 0.2

    for t in range(1, max_iter + 1):

        P = LB + np.random.rand(D) * (UB - LB)
        F_P = obj_fun(P)

        for i in range(N):

            # Phase 1: Moving Towards Prey (Exploration)
            I = np.random.randint(1, 3)
            r = np.random.rand(D)

            if F_P < Fit[i]:
                X_P1 = X[i] + r * (P - I * X[i])
            else:
                X_P1 = X[i] + r * (X[i] - P)

            X_P1 = np.clip(X_P1, LB, UB)
            F_P1 = obj_fun(X_P1)

            if F_P1 < Fit[i]:
                X[i] = X_P1.copy()
                Fit[i] = F_P1

            # Phase 2: Modified POA (Exploitation)
            Currentfit = Fit[i]
            Bestfit = F_best
            Worstfit = np.max(Fit)

            Denominator = Worstfit - Bestfit + Currentfit

            if abs(Denominator) < 1e-12:
                Denominator = 1e-12

            r = np.random.rand(D)

            X_P2 = X[i] + R * (1 - t / max_iter) * ((2 * Currentfit + Bestfit) / Denominator - 1) * X[i]   # PROPOSED Updation

            X_P2 = np.clip(X_P2, LB, UB)
            F_P2 = obj_fun(X_P2)

            if F_P2 < Fit[i]:
                X[i] = X_P2.copy()
                Fit[i] = F_P2

            # Update Global Best
            if Fit[i] < F_best:
                F_best = Fit[i]
                X_best = X[i].copy()

        curve[t - 1] = F_best

    ct = time.time() - ct

    return F_best, curve, X_best, ct
