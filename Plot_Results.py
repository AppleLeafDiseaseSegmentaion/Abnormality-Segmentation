import numpy as np
from itertools import cycle
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon
from prettytable import PrettyTable
from sklearn import metrics
from sklearn.metrics import roc_curve, confusion_matrix

No_of_Dataset = 3



def plot_results_conv():
    for l in range(No_of_Dataset):
        conv = np.load('Fitness.npy', allow_pickle=True)[l]
        ind = np.argsort(conv[:, conv.shape[1] - 1])
        x = conv[ind[0], :].copy()
        y = conv[4, :].copy()
        conv[4, :] = x
        conv[ind[0], :] = y

        Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
        Algorithm = ['SOA', 'DOA', 'OOA', 'POA', 'IPOA']

        colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
        markers = ['*', '*', '*', '*', '*']
        line_style = '-'

        Value = np.zeros((conv.shape[0], 5))
        for j in range(conv.shape[0]):
            Value[j, 0] = np.min(conv[j, :])
            Value[j, 1] = np.max(conv[j, :])
            Value[j, 2] = np.mean(conv[j, :])
            Value[j, 3] = np.median(conv[j, :])
            Value[j, 4] = np.std(conv[j, :])

        Table = PrettyTable()
        Table.add_column("Statistical", Statistics)
        for j in range(len(Algorithm)):
            Table.add_column(Algorithm[j], Value[j, :])

        print(
            f'---------------------- Dataset - {str(l + 1)} - Statistical Analysis ---------------------------------------')
        print(Table)

        plt.figure(figsize=(9, 6))
        iteration = np.arange(conv.shape[1])

        for m in range(conv.shape[0]):
            plt.plot(iteration, conv[m, :], color=colors[m], linestyle=line_style, marker=markers[m], linewidth=3,
                     markersize=9, label=Algorithm[m])
        plt.xlabel('Iteration', fontsize=13, fontweight='bold')
        plt.ylabel('Cost Function', fontsize=13, fontweight='bold')
        plt.xticks(fontsize=11, fontweight='bold')
        plt.yticks(fontsize=11, fontweight='bold')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False,
                   prop={'weight': 'bold', 'size': 11})
        plt.tight_layout()
        plt.savefig(f"./Results/Conv_{l + 1}.png", dpi=300)
        plt.show(block=False)
        plt.pause(2)
        plt.close()



def ROC_curve():
    for l in range(No_of_Dataset):
        lw = 2
        cls = ['CNN', 'VGG-16', 'Resnet', 'MobileNet', 'A-MobileNet']
        # Create a figure and axis
        fig, ax = plt.subplots()
        fig.canvas.manager.set_window_title('Roc Curve')
        Actual = np.load('Targets_' + str(l + 1) + '.npy', allow_pickle=True).astype('int')
        if l == 0:
            Actual = np.reshape(Actual, (-1, 1))
        per = round(Actual.shape[0] * 0.75)
        Actual = Actual[per:, :]
        colors = cycle(["#fe2f4a", "#8b88f8", "#fc824a", "lime", "black"])
        for i, color in zip(range(len(cls)), colors):
            Predicted = np.load('Y_Score_' + str(l + 1) + '.npy', allow_pickle=True)[i]
            false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual.ravel(), Predicted.ravel())
            plt.plot(
                false_positive_rate1,
                true_positive_rate1,
                color=color,
                lw=lw,
                label=cls[i],
            )
        plt.plot([0, 1], [0, 1], "k--", lw=lw)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        path = f"./Results/ROC_{l + 1}.png"
        plt.savefig(path)
        plt.show(block=False)
        plt.pause(2)
        plt.close()



def Plot_table():
    for l in range(No_of_Dataset):
        Eval = np.load('Eval_all_Epoch.npy', allow_pickle=True)[l]
        Graph_Term = np.array([0]).astype(int)
        Comparison = ['Algorithm', 'Classifier']
        Networks = [['Batch Size', 'SOA', 'DOA', 'OOA', 'POA', 'IPOA'],
                    ['Batch Size','CNN', 'VGG-16', 'Resnet', 'MobileNet', 'A-MobileNet']]
        variation = ['4', '8', '16', '32', '48']
        value = Eval[:, :, 4:]
        for m in range(len(Comparison)):
            Table = PrettyTable()
            Table.add_column(Networks[m][0], variation)
            for j in range(len(Networks[m]) - 1):
                if m == 1:  # for Network
                    k = len(Networks[m]) + j - 1
                else:
                    k = j
                Table.add_column(Networks[m][j + 1],
                                 [item for sublist in value[:, k, Graph_Term] for item in sublist])
            print(
                f'------------------------- Batch size - Dataset - {l + 1} -' +
                Comparison[m] + ' - Comparison - Accuracy  -------------------------------')
            print(Table)


def Plot_Results():
    # Terms for evaluation
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
             'NPV', 'FDR', 'F1 score', 'MCC', 'FOR', 'PT', 'CSI', 'BA', 'FM',
             'BM', 'MK', 'LR +', 'LR -', 'DOR', 'Prevalence']

    # Indices of terms to plot
    Graph_Term = [0, 1,  8, 6, 11]

    Alg = ['SOA', 'DOA', 'OOA', 'POA', 'IPOA']
    method = ['CNN', 'VGG-16', 'Resnet', 'MobileNet', 'A-MobileNet']

    # 🎨 Unique colors
    alg_colors = ['#7E1E9C', '#E50000', '#A9561E', '#008080', '#C20078']
    method_colors = ['#030764', '#ED0DD9', '#DBB40C', '#15B01A', '#13EAC9']

    for l in range(3):
        Eval = np.load('Eval_all_Batch.npy', allow_pickle=True)[l]
        KFOLD = ['1', '2', '3', '4', '5']

        for m in range(len(Graph_Term)):
            Graph = Eval[:, :, Graph_Term[m] + 4]

            plt.rcParams['font.weight'] = 'bold'
            plt.rcParams['axes.labelweight'] = 'bold'
            plt.rcParams['axes.titleweight'] = 'bold'

            x = np.arange(len(KFOLD))
            width = 0.15

            # ================= ALGORITHM PLOT =================
            plt.figure(figsize=(13, 6))

            bars_alg = []
            for i in range(5):
                bars_alg.append(
                    plt.bar(x + (i - 2) * width, Graph[:, i], width,
                            label=Alg[i], color=alg_colors[i])
                )

            # Add circles
            def add_circles(bars):
                for bar in bars:
                    h = bar.get_height()
                    cx = bar.get_x() + bar.get_width() / 2
                    plt.scatter(cx, h, s=200, facecolors='none',
                                edgecolors='black', linewidths=2, zorder=5)

            for b in bars_alg:
                add_circles(b)

            plt.xticks(x, KFOLD, fontsize=15, fontweight='bold')
            plt.yticks(fontweight='bold')
            plt.xlabel('Kfold', fontsize=15, fontweight='bold')
            plt.ylabel(Terms[Graph_Term[m]], fontsize=15, fontweight='bold')

            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                       ncol=5, frameon=False, prop={'weight': 'bold'})

            plt.grid(axis='y', linestyle='--', alpha=0.5)

            ax = plt.gca()
            for spine in ax.spines.values():
                spine.set_visible(False)

            plt.tight_layout()
            plt.savefig(f"./Results/Dataset_{l + 1}_{Terms[Graph_Term[m]]}_Alg.png", bbox_inches='tight')
            plt.show(block=False)
            plt.pause(2)
            plt.close()

            # ================= METHOD PLOT =================
            plt.figure(figsize=(13, 6))

            bars_meth = []
            for i in range(5):
                bars_meth.append(
                    plt.bar(x + (i - 2) * width, Graph[:, i + 5], width,
                            label=method[i], color=method_colors[i])
                )

            for b in bars_meth:
                add_circles(b)

            plt.xticks(x, KFOLD, fontsize=15, fontweight='bold')
            plt.yticks(fontweight='bold')
            plt.xlabel('Kfold', fontsize=15, fontweight='bold')
            plt.ylabel(Terms[Graph_Term[m]], fontsize=15, fontweight='bold')

            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                       ncol=5, frameon=False, prop={'weight': 'bold'})

            plt.grid(axis='y', linestyle='--', alpha=0.5)

            ax = plt.gca()
            for spine in ax.spines.values():
                spine.set_visible(False)

            plt.tight_layout()
            plt.savefig(f"./Results/Dataset_{l + 1}_{Terms[Graph_Term[m]]}_Method.png", bbox_inches='tight')
            plt.show(block=False)
            plt.pause(2)
            plt.close()


if __name__ == '__main__':
    plot_results_conv()
    ROC_curve()
    Plot_table()
    Plot_Results()
