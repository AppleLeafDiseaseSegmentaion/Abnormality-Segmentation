import numpy as np
from Glob_Vars import Glob_Vars
from Model_A_MobileNet import Model_A_MobileNet


def Objfun(Soln):
    Images = Glob_Vars.Images
    Target = Glob_Vars.Target
    if Soln.ndim == 2:
        v = Soln.shape[0]
        Fitn = np.zeros((Soln.shape[0], 1))
    else:
        v = 1
        Fitn = np.zeros((1, 1))
    for i in range(v):
        soln = np.array(Soln)

        if soln.ndim == 2:
            sol = Soln[i]
        else:
            sol = Soln
        learnper = round(Images.shape[0] * 0.75)
        train_data = Images[learnper:, :]
        train_target = Target[learnper:, :]
        test_data = Images[:learnper, :]
        test_target = Target[:learnper, :]
        hidden = 128
        Eval = Model_A_MobileNet(train_data, train_target, test_data, test_target, hidden, sol.astype('int'))
        Fitn[i] = (1 / Eval[7]) + Eval[7]  # (1 / Precision) + FNR
    return Fitn
