import numpy as np
from prettytable import PrettyTable


def Plot_Abulation():
    for l in range(3):
        evalabu = np.load('Eval_all_Epoch_Journ.npy', allow_pickle=True)[l]
        evalold = np.load('Eval_all_Epoch.npy', allow_pickle=True)[l]
        Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
                 'NPV', 'FDR', 'F1 score', 'MCC', 'FOR', 'PT', 'CSI', 'BA', 'FM',
                 'BM', 'MK', 'LR +', 'LR -', 'DOR', 'Prevalence']

        Classifier = ['TERMS', 'EAT', 'EASAT', 'EAST-CTL', 'EAAST-CTL', 'EAASSAT-CTL']
        valueold= evalold[4, :, 4:]
        valueabu = evalabu[4, :, 4:]

        Table = PrettyTable()
        Table.add_column(Classifier[0], Terms)
        Table.add_column(Classifier[1], valueabu[5, :])
        Table.add_column(Classifier[2], valueabu[6, :])
        Table.add_column(Classifier[3], valueabu[7, :])
        Table.add_column(Classifier[4], valueabu[8, :])
        Table.add_column(Classifier[5], valueold[9, :])

        print(f'-----------------------  Dataset - {l+1} -  Ablation Comparison - ',
              '-------------------------------')
        print(Table)

def Plot_method():
    for l in range(3):
        evalabu = np.load('Eval_all_Epoch_Journ.npy', allow_pickle=True)[l]
        evalold = np.load('Eval_all_Epoch.npy', allow_pickle=True)[l]
        Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
                 'NPV', 'FDR', 'F1 score', 'MCC', 'FOR', 'PT', 'CSI', 'BA', 'FM',
                 'BM', 'MK', 'LR +', 'LR -', 'DOR', 'Prevalence']

        Classifier = ['TERMS', 'Method 1', 'Method 2', 'Method 3', 'Method 4', 'BDT-A-BERiTv2']
        valueold = evalold[4, :, 4:]
        valueabu = evalabu[3, :, 4:]

        Table = PrettyTable()
        Table.add_column(Classifier[0], Terms)
        Table.add_column(Classifier[1], valueabu[5, :])
        Table.add_column(Classifier[2], valueabu[6, :])
        Table.add_column(Classifier[3], valueabu[7, :])
        Table.add_column(Classifier[4], valueabu[8, :])
        Table.add_column(Classifier[5], valueold[9, :])

        print(f'-----------------------  Dataset - {l+1} - Method Comparison - ',
              '-------------------------------')
        print(Table)

if __name__ == '__main__':
    Plot_method()
    Plot_Abulation()