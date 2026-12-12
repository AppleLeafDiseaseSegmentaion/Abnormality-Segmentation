
import time
import numpy as np


def OOA(X, obj_fun, LB, UB, max_iter):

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

    for t in range(1, max_iter + 1):

        for i in range(N):

            # Phase 1: Foraging Strategy (Exploration)
            FS = np.where(Fit < Fit[i])[0]

            if len(FS) > 0:
                k = np.random.choice(FS)
                SFS = X[k].copy()

                r = np.random.rand(D)
                I = np.random.randint(1, 3)

                X_P1 = X[i] + r * (SFS - I * X[i])
                X_P1 = np.clip(X_P1, LB, UB)

                F_P1 = obj_fun(X_P1)

                if F_P1 <= Fit[i]:
                    X[i] = X_P1.copy()
                    Fit[i] = F_P1

            # Phase 2: Nesting Skill (Exploitation)
            r = np.random.rand(D)

            X_P2 = X[i] + (1 - 2 * r) * ((UB - LB) / t)
            X_P2 = np.clip(X_P2, LB, UB)

            F_P2 = obj_fun(X_P2)

            if F_P2 <= Fit[i]:
                X[i] = X_P2.copy()
                Fit[i] = F_P2

            # Update Global Best
            if Fit[i] < F_best:
                F_best = Fit[i]
                X_best = X[i].copy()

        curve[t - 1] = F_best

    ct = time.time() - ct

    return F_best, curve, X_best, ct
