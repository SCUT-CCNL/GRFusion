import os
import logging
import numpy as np
import pandas as pd
import random
import pickle
import torch

import torch
from tqdm import tqdm

# Env
from data_loaders import *
from options import *
from train_test import train, test

from utils import getAggHazardCV, calcGradMetrics, CI_pm, mixed_collate

from networks import define_net


### 1. Initializes parser and device
opt = my_parse_args_pathgraphomic()
device = torch.device('cuda:{}'.format(opt.gpu_ids[0])) if opt.gpu_ids else torch.device('cpu')
print("Using device:", device)
if not os.path.exists(opt.checkpoints_dir): os.makedirs(opt.checkpoints_dir)
if not os.path.exists(os.path.join(opt.checkpoints_dir, opt.exp_name)): os.makedirs(os.path.join(opt.checkpoints_dir, opt.exp_name))
if not os.path.exists(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name)): os.makedirs(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name))

### 2. Initializes Data
use_patch, roi_dir = ('_patch_', 'all_st_patches_512') if opt.use_vgg_features else ('_', 'all_st')

data_cv_path = '%s/splits/my_data_cv_splits_graph.pkl' % (opt.dataroot) ### for grade
print("Loading %s" % data_cv_path)
print("Loading %s" % data_cv_path)
data_cv = pickle.load(open(data_cv_path, 'rb'))
data_cv_splits = data_cv['cv_splits']
graph = np.array(data_cv['gene_graph'])
graph = torch.tensor(graph).type((torch.FloatTensor))
graph = graph.to(device)

results = []

var_importance_mean_all = torch.zeros([opt.input_size_omic])
### 3. Sets-Up Main Loop
for k, data in data_cv_splits.items(): ###data: censor(e), survtime(t), grade(g)
    print("*******************************************")
    print("************** SPLIT (%d/%d) **************" % (k, len(data_cv_splits.items())))
    print("*******************************************")

    model = define_net(opt, k)

    #################################################
    ########### Train
    #################################################
    custom_data_loader_train = PathgraphomicDatasetLoader(opt, data, split='train', mode=opt.mode)
    train_loader_train = torch.utils.data.DataLoader(dataset=custom_data_loader_train, batch_size=opt.batch_size, shuffle=False, collate_fn=mixed_collate)
    data_cv['cv_splits'][k]['train']['x_path_embedding'] = np.zeros((len(data_cv['cv_splits'][k]['train']['x_patname']), 32))
    data_cv['cv_splits'][k]['train']['x_grph_embedding'] = np.zeros((len(data_cv['cv_splits'][k]['train']['x_patname']), 32))
    data_cv['cv_splits'][k]['train']['x_omic_embedding'] = np.zeros((len(data_cv['cv_splits'][k]['train']['x_patname']), 32))

    for epoch in tqdm(range(opt.epoch_count, opt.epoch_count+1)):

        model.eval()
        risk_pred_all, censor_all, survtime_all = np.array([]), np.array([]), np.array([])    # Used for calculating the C-Index
        loss_epoch, grad_acc_epoch = 0, 0

        for batch_idx, (x_path, x_grph, x_omic, censor, survtime, grade, index) in enumerate(train_loader_train):#
            censor = censor.to(device) if "surv" in opt.task else censor
            grade = grade.to(device) if "grad" in opt.task else grade
            x_path = x_path.to(device)
            x_grph = x_grph.to(device)
            x_omic = x_omic.to(device)
            _, pred, path_vec, grph_vec, omic_vec = model(x_path=x_path, x_grph=x_grph, x_omic=x_omic, gene_adj=graph)
            data_cv['cv_splits'][k]['train']['x_path_embedding'][index] = np.array(path_vec.cpu())
            data_cv['cv_splits'][k]['train']['x_grph_embedding'][index] = np.array(grph_vec.cpu())
            data_cv['cv_splits'][k]['train']['x_omic_embedding'][index] = np.array(omic_vec.cpu())

    #################################################
    ########### Test
    #################################################
    data_cv['cv_splits'][k]['test']['x_path_embedding'] = np.zeros((len(data_cv['cv_splits'][k]['test']['x_patname']), 32))
    data_cv['cv_splits'][k]['test']['x_grph_embedding'] = np.zeros((len(data_cv['cv_splits'][k]['test']['x_patname']), 32))
    data_cv['cv_splits'][k]['test']['x_omic_embedding'] = np.zeros((len(data_cv['cv_splits'][k]['test']['x_patname']), 32))
    custom_data_loader_test = PathgraphomicDatasetLoader(opt, data, split='test', mode=opt.mode)
    test_loader_test = torch.utils.data.DataLoader(dataset=custom_data_loader_test, batch_size=opt.batch_size, shuffle=False, collate_fn=mixed_collate)

    for epoch in tqdm(range(opt.epoch_count, opt.epoch_count+1)):

        model.eval()
        risk_pred_all, censor_all, survtime_all = np.array([]), np.array([]), np.array([])    # Used for calculating the C-Index
        loss_epoch, grad_acc_epoch = 0, 0

        for batch_idx, (x_path, x_grph, x_omic, censor, survtime, grade, index) in enumerate(test_loader_test):#
            censor = censor.to(device) if "surv" in opt.task else censor
            grade = grade.to(device) if "grad" in opt.task else grade
            x_path = x_path.to(device)
            x_grph = x_grph.to(device)
            x_omic = x_omic.to(device)
            _, pred, path_vec, grph_vec, omic_vec = model(x_path=x_path, x_grph=x_grph, x_omic=x_omic, gene_adj=graph)
            data_cv['cv_splits'][k]['test']['x_path_embedding'][index] = np.array(path_vec.cpu())
            data_cv['cv_splits'][k]['test']['x_grph_embedding'][index] = np.array(grph_vec.cpu())
            data_cv['cv_splits'][k]['test']['x_omic_embedding'][index] = np.array(omic_vec.cpu())

pickle.dump(data_cv, open(os.path.join('data_cv_embedding_1.pkl'), 'wb'))