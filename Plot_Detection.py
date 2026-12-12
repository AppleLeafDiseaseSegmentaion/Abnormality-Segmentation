import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from prettytable import PrettyTable


def rounded_bar(ax, x, height, width=0.3, color='b', marker='o', label=None, radius=0.05):
    for xi, h in zip(x, height):
        if h >= 0:
            y0 = 0
            hh = h
        else:
            y0 = h
            hh = -h

        bbox = FancyBboxPatch(
            (xi - width / 2, y0), width, hh,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            linewidth=0, facecolor=color
        )
        ax.add_patch(bbox)

        ax.text(xi, h / 2, f"{h:.6f}", ha='center', va='center',
                color='white', fontsize=10, fontweight='bold', rotation=90)

        ax.plot(xi, h, marker=marker, markersize=10,
                markerfacecolor='white', markeredgecolor=color, markeredgewidth=2)

    if label is not None:
        ax.bar(0, 0, width, color=color, label=label)


No_of_Dataset = 3

def Plot_Results_seg_method():
    Terms = ['Dice Coefficient', 'IOU', 'Accuracy']
    Graph_Term = [0, 1, 2]
    Classifier = ['Linear', 'ReLU', 'TanH', 'Sigmoid', 'Softmax']
    for l in range(No_of_Dataset):
        Eval = np.load('Eval_Seg.npy', allow_pickle=True)[l]

        bar_width = 0.25
        corner_radius = 0.05
        gap_between_groups = 0.6

        # 5 Colors
        colors = ["#8B0000", "#06470C", "#003366", "#4B0082", "#2F4F4F"]

        # 5 Markers
        markers = ["o", "s", "D", "^", "P"]

        # 5 Model Names
        labels = ['Unet', 'ResUnet', 'MobileUnet', 'DenseUnet', 'Mobile-Unet++']

        for j in range(len(Graph_Term)):
            Graph = Eval[:, :, Graph_Term[j] + 4]

            base_x = np.arange(len(Classifier)) * (6 * bar_width + gap_between_groups)

            fig, ax = plt.subplots(figsize=(14, 6))

            for i in range(5):
                rounded_bar(ax,
                            base_x + i * bar_width,
                            Graph[:, 5 + i],  # assuming consecutive columns
                            width=bar_width,
                            color=colors[i],
                            marker=markers[i],
                            label=labels[i],
                            radius=corner_radius)

            ax.set_ylim(0, 1)
            ax.tick_params(axis='y', labelsize=12)
            ax.set_ylabel(Terms[Graph_Term[j]], fontsize=14, fontweight='bold')
            ax.set_xlabel('Activation Function', fontsize=14, fontweight='bold')

            # Center xticks
            tick_positions = base_x + 2 * bar_width
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(Classifier, fontsize=12, fontweight='bold')

            ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                      ncol=5, fancybox=True, shadow=True,
                      prop={'family': 'serif', 'size': 12})

            path = f"./Results/Dataset_{l + 1}_Activation_Seg_{Terms[Graph_Term[j]]}_Method.png"
            plt.savefig(path, dpi=600)
            plt.show(block=False)
            plt.pause(1)
            plt.close()

def plot_results_seg_table():
    Eval_all = np.load('Eval_all_seg.npy', allow_pickle=True)
    Terms = ['Dice Coefficient', 'Jaccard', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
             'NPV',
             'FDR', 'F1-Score', 'MCC']
    Dataset = ['Dataset 1', 'Dataset 2', 'Dataset 3']

    Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
    Full = ['TERMS', 'Unet', 'ResUnet', 'MobileUnet', 'DenseUnet', 'Mobile-Unet++']

    for n in range(Eval_all.shape[0]):
        value_all = Eval_all[n, :]
        stats = np.zeros((value_all[0].shape[1] - 4, value_all.shape[0] + 4, 5))
        for i in range(4, value_all[0].shape[1] - 9):
            for j in range(value_all.shape[0] + 4):
                if j < value_all.shape[0]:
                    stats[i, j, 0] = np.max(value_all[j][:, i])
                    stats[i, j, 1] = np.min(value_all[j][:, i])
                    stats[i, j, 2] = np.mean(value_all[j][:, i])
                    stats[i, j, 3] = np.median(value_all[j][:, i])
                    stats[i, j, 4] = np.std(value_all[j][:, i])


            Table = PrettyTable()
            Table.add_column(Full[0], Statistics)
            Table.add_column(Full[1], stats[i, 5, :])
            Table.add_column(Full[2], stats[i, 6, :])
            Table.add_column(Full[3], stats[i, 7, :])
            Table.add_column(Full[4], stats[i, 8, :])
            Table.add_column(Full[5], stats[i, 4, :])
            print('-------------------------------------------------- ', Dataset[n], Terms[i - 4],
                  'Comparison for Segmentation -------------------------------------------------')
            print(Table)


if __name__ == '__main__':
    Plot_Results_seg_method()
    plot_results_seg_table()
