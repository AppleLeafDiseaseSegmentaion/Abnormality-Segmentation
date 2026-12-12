import cv2
from pathlib import Path
from DOA import DOA
from DenseUnet import DenseUnet
from MobileUnet import MobileUnet
from Mobile_UnetPP import Mobile_UnetPP
from Model_A_MobileNet import Model_A_MobileNet
from Model_CNN import Model_CNN
from Model_Resnet import Model_Resnet
from Model_VGG16 import Model_VGG16
from OOA import OOA
from POA import POA
from PROPOSED import PROPOSED
from Plot_Results import *
from Plot_Table import *
from ResUnet import ResUnet
from Unet import Unet
from numpy import matlib
from tqdm import tqdm
from Glob_Vars import Glob_Vars
from Image_results import *
from Objfun import Objfun
from Plot_Detection import *
from SOA import SOA


def Read_Dataset(DATASET_PATH, DATASET_ID):
    IMAGE_SIZE = (128, 128)
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    image_files = [p for p in Path(DATASET_PATH).rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS]
    samples = [(p, p.parent.name) for p in image_files]
    class_names = sorted(set(label for _, label in samples))
    class_mapping = {name: index for index, name in enumerate(class_names)}
    Images, Targets = [], []
    for image_path, class_name in tqdm(samples):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, IMAGE_SIZE)
        Images.append(image)
        Targets.append(class_mapping[class_name])
    Images = np.array(Images, dtype=np.uint8)
    Targets = np.array(Targets, dtype=np.int64)
    np.save(f'Images_{DATASET_ID}.npy', Images)
    np.save(f'Target_{DATASET_ID}.npy', Targets)
    np.save(f'Groundtruth_{DATASET_ID}.npy', Targets.copy())
    print(f'Dataset {DATASET_ID}:', Images.shape, Targets.shape)

no_of_datasets = 3

# Read Datasets
an = 0
if an == 1:
    DATASETS = {'Dataset/Dataset_1/PlantVillage-Dataset/raw/color': 1, 'Dataset/Dataset_2/plantifydr-dataset': 2,
                'Dataset/Dataset_3/apple-tree-leaf-disease-dataset': 3}
    for path, dataset_id in DATASETS.items():
        Read_Dataset(path, dataset_id)

# Segmentation
an = 0
if an == 1:
    Eval_all = []
    for a in range(no_of_datasets):
        Images = np.load('Images_' + str(a + 1) + '.npy', allow_pickle=True)
        Target = np.load('Groundtruth_' + str(a + 1) + '.npy', allow_pickle=True)
        Eval = np.zeros((5, 16))
        Eval[0, :], Image1 = Unet(Images, Target)
        Eval[1, :], Image2 = ResUnet(Images, Target)
        Eval[2, :], Image3 = MobileUnet(Images, Target)
        Eval[3, :], Image4 = DenseUnet(Images, Target)
        Eval[4, :], Image5 = Mobile_UnetPP(Images, Target)
        np.save('Segmented_Images_' + str(a + 1) + '.npy', Image5)
        Eval_all.append(Eval)
    np.save('Eval_all_seg.npy', Eval_all)


# Optimization for Classification
an = 0
if an == 1:
    sol = []
    fitness = []
    for k in range(no_of_datasets):
        Images = np.load('Segmented_Images_' + str(k + 1) + '.npy', allow_pickle=True)
        Target = np.load('Targets_' + str(k + 1) + '.npy', allow_pickle=True)
        Glob_Vars.Images = Images
        Glob_Vars.Target = Target
        Npop = 10
        Chlen = 3 # Hidden Neuron Count, Learning Rate, No of epoches in MobileNet
        xmin = matlib.repmat([5, 0.01, 5], Npop, 1)
        xmax = matlib.repmat([255, 0.99, 50], Npop, 1)
        fname = Objfun
        initsol = np.zeros((Npop, Chlen))
        for p1 in range(initsol.shape[0]):
            for p2 in range(initsol.shape[1]):
                initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
        Max_iter = 50

        print("SOA...")
        [bestfit1, fitness1, bestsol1, time1] = SOA(initsol, fname, xmin, xmax, Max_iter)

        print("DOA...")
        [bestfit2, fitness2, bestsol2, time2] = DOA(initsol, fname, xmin, xmax, Max_iter)

        print("OOA...")
        [bestfit3, fitness3, bestsol3, time3] = OOA(initsol, fname, xmin, xmax, Max_iter)

        print("POA...")
        [bestfit4, fitness4, bestsol4, time4] = POA(initsol, fname, xmin, xmax, Max_iter)

        print("PROPOSED...")
        [bestfit5, fitness5, bestsol5, time5] = PROPOSED(initsol, fname, xmin, xmax, Max_iter)

        sol.append([bestsol1, bestsol2, bestsol3, bestsol4, bestsol5])
        fitness.append([fitness1.ravel(), fitness2.ravel(), fitness3.ravel(), fitness4.ravel(), fitness5.ravel()])

    np.save('BestSol.npy', sol)
    np.save('Fitness.npy', fitness)

# Classification
an = 0
if an == 1:
    EV = []
    for k in range(no_of_datasets):
        Images = np.load('Segmented_Images_' + str(k + 1) + '.npy', allow_pickle=True)
        Target = np.load('Targets_' + str(k + 1) + '.npy', allow_pickle=True)
        BestSol = np.load('BestSol.npy', allow_pickle=True)[k][4, :]
        EVAL = []
        Act = ['Linear', 'ReLU', 'TanH', 'Sigmoid', 'Softmax']
        for learn in range(len(Act)):
            learnperc = round(Images.shape[0] * 0.75)
            Train_Data = Images[:learnperc, :]
            Train_Target = Target[:learnperc, :]
            Test_Data = Images[learnperc:, :]
            Test_Target = Target[learnperc:, :]
            Eval = np.zeros((10, 25))
            for j in range(BestSol.shape[0]):
                print(learn, j)
                sol = np.round(BestSol[j, :]).astype(np.int16)
                Eval[j, :], Detect = Model_A_MobileNet(Train_Data, Train_Target, Test_Data, Test_Target, Act[learn],
                                                sol)
            Eval[5, :] = Model_CNN(Train_Data, Train_Target, Test_Data, Test_Target, Act[learn])
            Eval[6, :] = Model_VGG16(Train_Data, Train_Target, Test_Data, Test_Target, Act[learn])
            Eval[7, :] = Model_Resnet(Train_Data, Train_Target, Test_Data, Test_Target, Act[learn])
            Eval[8, :] = Model_A_MobileNet(Train_Data, Train_Target, Test_Data, Test_Target, Act[learn])
            Eval[9, :] = Eval[4, :]
            EVAL.append(Eval)
        EV.append(EVAL)
    np.save('Eval_all_Act.npy', EV)  # Save the Eval_all

Image_Results()
Plot_Results_seg_method()
plot_results_seg_table()
plot_results_conv()
ROC_curve()
Plot_table()
Plot_Results()
Plot_method()
Plot_Abulation()
