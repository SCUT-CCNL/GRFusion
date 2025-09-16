
import pandas as pd
import numpy as np
import pickle
from PIL import Image
import os
# os.chdir("/Users/tankaiwen/CCNL/PathomicFusion")

data_cv_path ='./data/TCGA_GBMLGG/splits/gbmlgg15cv_all_st_0_1_0.pkl'
data_cv = pickle.load(open(data_cv_path, 'rb'))
data_cv_splits = data_cv['cv_splits']
Image_names = np.concatenate((data_cv_splits[1]['train']['x_path'], data_cv_splits[1]['test']['x_path']))
label = np.concatenate((data_cv_splits[1]['train']['g'], data_cv_splits[1]['test']['g']))

print("x")

# import cv2
from time import time
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from mpl_toolkits.mplot3d import Axes3D
from sklearn import datasets #手写数据集要用到
from sklearn.manifold import TSNE
#该函数是关键，需要根据自己的数据加以修改，将图片存到一个np.array里面，并且制作标签
#因为是两类数据，所以我分别用0,1来表示
def get_data(Image_names): #Input_path为你自己原始数据存储路径，我的路径就是上面的'./Images'
    data=[]
    for image in Image_names:
        im = Image.open(image)
        matrix = np.asarray(im)
        vector = matrix.flatten().tolist()
        data.append(vector)
    return data

def plot_embedding_2D(data, label, title):
    x_min, x_max = np.min(data, 0), np.max(data, 0)
    data = (data - x_min) / (x_max - x_min)
    fig = plt.figure()
    for i in range(data.shape[0]):
        plt.text(data[i, 0], data[i, 1], str(label[i]),
                 color=plt.cm.Set1(label[i]),
                 fontdict={'weight': 'bold', 'size': 9})
    plt.xticks([])
    plt.yticks([])
    plt.title(title)
    return fig
def plot_embedding_3D(data,label,title):
    x_min, x_max = np.min(data,axis=0), np.max(data,axis=0)
    data = (data- x_min) / (x_max - x_min)
    ax = plt.figure().add_subplot(111,projection='3d')
    for i in range(data.shape[0]):
        ax.text(data[i, 0], data[i, 1], data[i,2],str(label[i]), color=plt.cm.Set1(label[i]),fontdict={'weight': 'bold', 'size': 9})
    return fig

data= np.array(get_data(Image_names)) #根据自己的路径合理更改

print('Begining......') #时间会较长，所有处理完毕后给出finished提示
tsne_2D = TSNE(n_components=2, init='pca', random_state=0) #调用TSNE
result_2D = tsne_2D.fit_transform(data)
#调用上面的两个函数进行可视化
fig1 = plot_embedding_2D(result_2D, label,'t-SNE')
# plt.show(fig1)
fig1.savefig("tSNE_010.png")