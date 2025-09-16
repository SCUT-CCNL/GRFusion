# Base / Native
import csv
from collections import Counter
import copy
import json
import functools
import gc
import logging
import math
import os
import pdb
import pickle
import random
import sys
import tables
import time
from tqdm import tqdm

# Numerical / Array
import numpy as np

# Torch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch import Tensor
from torch.autograd import Variable
from torch.nn import init, Parameter
from torch.utils.data import DataLoader
from torch.utils.model_zoo import load_url as load_state_dict_from_url
from torchvision import datasets, transforms
import torch.optim.lr_scheduler as lr_scheduler
# from torch_geometric.nn import GCNConv, SAGEConv, GraphConv, GatedGraphConv, GATConv
#from sage_conv import SAGEConv
#from torch_geometric.nn import GraphConv, TopKPooling, SAGPooling
#from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
#from torch_geometric.transforms.normalize_features import NormalizeFeatures

from sparsegnc_layer import sparsegcn
from featureweightedgcn_layer import fwgcn

# pip install adabound
import adabound
import snf

# Env
from fusion import *
# from options import parse_args
from utils import *


################
# Network Utils
################
def define_net(opt, k):
    net = None
    act_1 = define_act_layer(act_type=opt.act_type_1)
    act_2 = define_act_layer(act_type=opt.act_type_2)
    init_max = True if opt.init_type == "max" else False

    if opt.mode == "path":
        net = get_vgg(path_dim=opt.path_dim, act_1=act_1, act_2=act_2, label_dim_1=opt.label_dim_1, label_dim_2=opt.label_dim_2)
    elif opt.mode == "graph": ##CUDA error: invalid device function
        net = GraphNet(grph_dim=opt.grph_dim, dropout_rate=opt.dropout_rate, GNN=opt.GNN, use_edges=opt.use_edges, pooling_ratio=opt.pooling_ratio, act_1=act_1, act_2=act_2, label_dim_1=opt.label_dim_1, label_dim_2=opt.label_dim_2, init_max=init_max)
    elif opt.mode == "omic":
        # net = MaxNet(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act_1=act_1, act_2=act_2, label_dim_1=opt.label_dim_1, label_dim_2=opt.label_dim_2, init_max=init_max)
        net = SGCN(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act_1=act_1, act_2=act_2, label_dim_1=opt.label_dim_1, label_dim_2=opt.label_dim_2, init_max=init_max)
        # net = HiGCN(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act=act, label_dim=opt.label_dim, init_max=init_max)
    elif opt.mode == "graphomic":
        net = GraphomicNet(opt=opt, act=act, k=k)
    elif opt.mode == "pathomic":
        net = PathomicNet(opt=opt, act_1=act_1, act_2=act_2, k=k)
    elif opt.mode == "pathomic_ae":
        net = PathomicNet_AE(opt=opt, act=act, k=k)
    elif opt.mode == "pathgraphomic" or opt.mode == "pathgraphomic_surv_grad":
        net = PathgraphomicNet(opt=opt, act_1=act_1, act_2=act_2, k=k)
    elif opt.mode == "pathpath":
        net = PathpathNet(opt=opt, act=act, k=k)
    elif opt.mode == "graphgraph":
        net = GraphgraphNet(opt=opt, act=act, k=k)
    elif opt.mode == "omicomic":
        net = OmicomicNet(opt=opt, act=act, k=k)
    elif opt.mode == "myfusion":
        net = MyFusion(opt=opt, act=act, k=k)
    else:
        raise NotImplementedError('model [%s] is not implemented' % opt.model)
    return init_net(net, opt.init_type, opt.init_gain, opt.gpu_ids)


def define_optimizer(opt, model):
    optimizer = None
    if opt.optimizer_type == 'adabound':
        optimizer = adabound.AdaBound(model.parameters(), lr=opt.lr, final_lr=opt.final_lr)
    elif opt.optimizer_type == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr, betas=(opt.beta1, opt.beta2), weight_decay=opt.weight_decay)
    elif opt.optimizer_type == 'adagrad':
        optimizer = torch.optim.Adagrad(model.parameters(), lr=opt.lr, weight_decay=opt.weight_decay, initial_accumulator_value=0.1)
    else:
        raise NotImplementedError('initialization method [%s] is not implemented' % opt.optimizer)
    return optimizer


def define_reg(opt, model):
    loss_reg = None
    
    if opt.reg_type == 'none':
        loss_reg = 0
    elif opt.reg_type == 'path':
        loss_reg = regularize_path_weights(model=model)
    elif opt.reg_type == 'mm':
        loss_reg = regularize_MM_weights(model=model)
    elif opt.reg_type == 'all':
        loss_reg = regularize_weights(model=model)
    elif opt.reg_type == 'omic':
        loss_reg = regularize_MM_omic(model=model)
    else:
        raise NotImplementedError('reg method [%s] is not implemented' % opt.reg_type)
    return loss_reg


def define_scheduler(opt, optimizer):
    if opt.lr_policy == 'linear':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + opt.epoch_count - opt.niter) / float(opt.niter_decay + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif opt.lr_policy == 'exp':
        scheduler = lr_scheduler.ExponentialLR(optimizer, 0.1, last_epoch=-1)
    elif opt.lr_policy == 'step':
       scheduler = lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
    elif opt.lr_policy == 'plateau':
       scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, threshold=0.01, patience=5)
    elif opt.lr_policy == 'cosine':
       scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.niter, eta_min=0)
    else:
       return NotImplementedError('learning rate policy [%s] is not implemented', opt.lr_policy)
    return scheduler

def define_act_layer(act_type='Tanh'):
    if act_type == 'Tanh':
        act_layer = nn.Tanh()
    elif act_type == 'ReLU':
        act_layer = nn.ReLU()
    elif act_type == 'Sigmoid':
        act_layer = nn.Sigmoid()
    elif act_type == 'LSM':
        act_layer = nn.LogSoftmax(dim=1)
    elif act_type == "none":
        act_layer = None
    else:
        raise NotImplementedError('activation layer [%s] is not found' % act_type)
    return act_layer


def define_bifusion(fusion_type, skip=1, use_bilinear=1, gate1=1, gate2=1, dim1=32, dim2=32, scale_dim1=1, scale_dim2=1, mmhid=64, dropout_rate=0.25):
    fusion = None
    if fusion_type == 'pofusion':
        fusion = BilinearFusion(skip=skip, use_bilinear=use_bilinear, gate1=gate1, gate2=gate2, dim1=dim1, dim2=dim2, scale_dim1=scale_dim1, scale_dim2=scale_dim2, mmhid=mmhid, dropout_rate=dropout_rate)
    else:
        raise NotImplementedError('fusion type [%s] is not found' % fusion_type)
    return fusion


# def define_trifusion(fusion_type, skip=1, use_bilinear=1, gate1=1, gate2=1, gate3=3, dim1=32, dim2=32, dim3=32, scale_dim1=1, scale_dim2=1, scale_dim3=1, mmhid=96, dropout_rate=0.25):
def define_trifusion(opt, act, k):
    fusion = None
    if opt.fusion_type == 'pofusion_A':
        fusion = TrilinearFusion_A(skip=skip, use_bilinear=use_bilinear, gate1=gate1, gate2=gate2, gate3=gate3, dim1=dim1, dim2=dim2, dim3=dim3, scale_dim1=scale_dim1, scale_dim2=scale_dim2, scale_dim3=scale_dim3, mmhid=mmhid, dropout_rate=dropout_rate)
    elif opt.fusion_type == 'pofusion_B':
        fusion = TrilinearFusion_B(skip=skip, use_bilinear=use_bilinear, gate1=gate1, gate2=gate2, gate3=gate3, dim1=dim1, dim2=dim2, dim3=dim3, scale_dim1=scale_dim1, scale_dim2=scale_dim2, scale_dim3=scale_dim3, mmhid=mmhid, dropout_rate=dropout_rate)
    elif opt.fusion_type == 'myfusion':
        fusion = MyFusion(opt=opt, act=act, k=k)

    else:
        raise NotImplementedError('fusion type [%s] is not found' % fusion_type)
    return fusion

############
# HiGCN, no good
############
class HiGCN(nn.Module):
    def __init__(self, input_dim=80, omic_dim=32, dropout_rate=0.25, act=None, label_dim=1, init_max=True):
        super(HiGCN, self).__init__()
        hidden = [64, 48, 32, 32]
        self.act = act

        self.encoder0_sgcn = sparsegcn(input_dim, input_dim)
        self.encoder0_selu = nn.SELU()
        self.encoder0_alphadropout = nn.AlphaDropout(p=dropout_rate, inplace=False)

        self.encoder1_fwgcn = fwgcn(input_dim, input_dim)
        self.encoder1_selu = nn.SELU()
        self.encoder1_alphadropout = nn.AlphaDropout(p=dropout_rate, inplace=False)

        encoder1 = nn.Sequential(
            nn.Linear(input_dim, hidden[0]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder2 = nn.Sequential(
            nn.Linear(hidden[0], hidden[1]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder3 = nn.Sequential(
            nn.Linear(hidden[1], hidden[2]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder4 = nn.Sequential(
            nn.Linear(hidden[2], omic_dim),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        self.encoder = nn.Sequential(encoder1, encoder2, encoder3, encoder4)
        self.classifier = nn.Sequential(nn.Linear(omic_dim, label_dim))

        if init_max: init_max_weights(self)

        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        x = kwargs['x_omic']
        gene_adj = kwargs['gene_adj']
        # adj = kwargs['adj']
        x = self.encoder0_sgcn(x, gene_adj)
        x = self.encoder0_selu(x)
        x = self.encoder0_alphadropout(x)

        x = self.encoder1_fwgcn(x, adj)
        x = self.encoder1_selu(x)
        x = self.encoder1_alphadropout(x)

        features = self.encoder(x)
        out = self.classifier(features)
        if self.act is not None:
            out = self.act(out)

            if isinstance(self.act, nn.Sigmoid):
                out = out * self.output_range + self.output_shift

        return features, out
############
# SGCN
############
class SGCN(nn.Module):
    def __init__(self, input_dim=80, omic_dim=32, dropout_rate=0.25, act_1=None, act_2=None, label_dim_1=1, label_dim_2=1,  init_max=True):
        super(SGCN, self).__init__()
        hidden = [64, 48, 32, 32]
        self.act_1 = act_1
        self.act_2 = act_2

        self.encoder0_sgcn = sparsegcn(input_dim, input_dim)
        self.encoder0_selu = nn.SELU()
        self.encoder0_alphadropout = nn.AlphaDropout(p=dropout_rate, inplace=False)

        encoder1 = nn.Sequential(
            nn.Linear(input_dim, hidden[0]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder2 = nn.Sequential(
            nn.Linear(hidden[0], hidden[1]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder3 = nn.Sequential(
            nn.Linear(hidden[1], hidden[2]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder4 = nn.Sequential(
            nn.Linear(hidden[2], omic_dim),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder1_2 = nn.Sequential(
            nn.Linear(input_dim, hidden[0]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder2_2 = nn.Sequential(
            nn.Linear(hidden[0], hidden[1]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder3_2 = nn.Sequential(
            nn.Linear(hidden[1], hidden[2]),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder4_2 = nn.Sequential(
            nn.Linear(hidden[2], omic_dim),
            nn.SELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        self.encoder_1 = nn.Sequential(encoder1, encoder2, encoder3, encoder4)
        self.encoder_2 = nn.Sequential(encoder1_2, encoder2_2, encoder3_2, encoder4_2)

        self.classifier_1 = nn.Sequential(nn.Linear(omic_dim, label_dim_1))
        self.classifier_2 = nn.Sequential(nn.Linear(omic_dim, label_dim_2))

        if init_max: init_max_weights(self)

        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        x = kwargs['x_omic']
        gene_adj = kwargs['gene_adj']
        # clin = kwargs["clin"]
        x = self.encoder0_sgcn(x, gene_adj)
        x = self.encoder0_selu(x)
        x = self.encoder0_alphadropout(x)

        features_1 = self.encoder_1(x)
        # # features_1 = torch.cat((features_1, clin), axis=1)
        out_1 = self.classifier_1(features_1)

        features_2 = self.encoder_2(x)
        # features_2 = torch.cat((features_2, clin), axis=1)
        out_2 = self.classifier_2(features_2)

        if self.act_1 is not None:
            out_1 = self.act_1(out_1)
            out_2 = self.act_2(out_2)

            if isinstance(self.act_1, nn.Sigmoid):
                out_1 = out_1 * self.output_range + self.output_shift

        return x, features_1, features_2, out_1, out_2


############
# Omic Model
############
class MaxNet(nn.Module):
    def __init__(self, input_dim=80, omic_dim=32, dropout_rate=0.25, act_1=None, act_2=None, label_dim_1=1, label_dim_2=2, init_max=True):
        super(MaxNet, self).__init__()
        hidden = [64, 48, 32, 32]
        self.act_1 = act_1
        self.act_2 = act_2

        self.encoder0 = nn.Linear(input_dim, input_dim)
        self.encoder0_elu = nn.ELU()
        self.encoder0_alphadropout = nn.AlphaDropout(p=dropout_rate, inplace=False)

        encoder1 = nn.Sequential(
            nn.Linear(input_dim, hidden[0]),
            nn.ELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder2 = nn.Sequential(
            nn.Linear(hidden[0], hidden[1]),
            nn.ELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder3 = nn.Sequential(
            nn.Linear(hidden[1], hidden[2]),
            nn.ELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder4 = nn.Sequential(
            nn.Linear(hidden[2], omic_dim),
            nn.ELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder1_2 = nn.Sequential(
            nn.Linear(input_dim, hidden[0]),
            nn.ELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder2_2 = nn.Sequential(
            nn.Linear(hidden[0], hidden[1]),
            nn.ELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder3_2 = nn.Sequential(
            nn.Linear(hidden[1], hidden[2]),
            nn.ELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        encoder4_2 = nn.Sequential(
            nn.Linear(hidden[2], omic_dim),
            nn.ELU(),
            nn.AlphaDropout(p=dropout_rate, inplace=False))

        self.encoder_1 = nn.Sequential(encoder1, encoder2, encoder3, encoder4)
        self.encoder_2 = nn.Sequential(encoder1_2, encoder2_2, encoder3_2, encoder4_2)
        self.classifier_1 = nn.Sequential(nn.Linear(omic_dim, label_dim_1))
        self.classifier_2 = nn.Sequential(nn.Linear(omic_dim, label_dim_2))

        if init_max: init_max_weights(self)

        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        x = kwargs['x_omic']
        ### for _2
        x = self.encoder0(x)
        x = self.encoder0_elu(x)
        x = self.encoder0_alphadropout(x)
        ### end _2
        # clin = kwargs["clin"]
        features_1 = self.encoder_1(x)
        features_2 = self.encoder_2(x)
        # features = torch.cat((features, clin), axis=1)
        out_1 = self.classifier_1(features_1)
        out_2 = self.classifier_2(features_2)
        if self.act_1 is not None:
            out_1 = self.act_1(out_1)
            out_2 = self.act_2(out_2)

            if isinstance(self.act_1, nn.Sigmoid):
                out_1 = out_1 * self.output_range + self.output_shift

        return features_1, features_2, out_1, out_2

############
# Graph Model
############
class NormalizeFeaturesV2(object):
    r"""Column-normalizes node features to sum-up to one."""

    def __call__(self, data):
        data.x = data.x / data.x.max(0, keepdim=True)[0]#.type(torch.cuda.FloatTensor)
        return data

    def __repr__(self):
        return '{}()'.format(self.__class__.__name__)

class NormalizeFeaturesV2(object):
    r"""Column-normalizes node features to sum-up to one."""

    def __call__(self, data):
        data.x[:, :12] = data.x[:, :12] / data.x[:, :12].max(0, keepdim=True)[0]
        data.x = data.x.type(torch.cuda.FloatTensor)
        return data

    def __repr__(self):
        return '{}()'.format(self.__class__.__name__)


class NormalizeEdgesV2(object):
    r"""Column-normalizes node features to sum-up to one."""

    def __call__(self, data):
        data.edge_attr = data.edge_attr.type(torch.cuda.FloatTensor)
        data.edge_attr = data.edge_attr / data.edge_attr.max(0, keepdim=True)[0]#.type(torch.cuda.FloatTensor)
        return data

    def __repr__(self):
        return '{}()'.format(self.__class__.__name__)


class GraphNet(torch.nn.Module):
    def __init__(self, features=1036, nhid=128, grph_dim=32, nonlinearity=torch.tanh, 
        dropout_rate=0.25, GNN='GCN', use_edges=0, pooling_ratio=0.20, act_1=None, act_2=None, label_dim_1=1, label_dim_2=1, init_max=True):
        super(GraphNet, self).__init__()

        self.dropout_rate = dropout_rate
        self.use_edges = use_edges
        self.act_1 = act_1
        self.act_2 = act_2

        self.conv1 = SAGEConv(features, nhid) #by KT. in v.1.5.0 normalized=True == v1.3.0.  -----直接改成1.3.0的源码(./sage_conv.py)
        self.pool1 = SAGPooling(nhid, ratio=pooling_ratio, GNN=torch_geometric.nn.conv.SAGEConv)#by KT. 等价于v.1.3.0的self.pool1 = SAGPooling(nhid, ratio=pooling_ratio, gnn=GNN)
        self.conv2 = SAGEConv(nhid, nhid)
        self.pool2 = SAGPooling(nhid, ratio=pooling_ratio, GNN=torch_geometric.nn.conv.SAGEConv)
        self.conv3 = SAGEConv(nhid, nhid)
        self.pool3 = SAGPooling(nhid, ratio=pooling_ratio, GNN=torch_geometric.nn.conv.SAGEConv)

        self.lin1 = torch.nn.Linear(nhid*2, nhid)
        self.lin2 = torch.nn.Linear(nhid, grph_dim)
        self.lin3 = torch.nn.Linear(grph_dim, label_dim_1)

        self.lin1_2 = torch.nn.Linear(nhid*2, nhid)
        self.lin2_2 = torch.nn.Linear(nhid, grph_dim)
        self.lin3_2 = torch.nn.Linear(grph_dim, label_dim_2)

        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

        if init_max: 
            init_max_weights(self)
            print("Initialzing with Max")

    def forward(self, **kwargs):
        data = kwargs['x_grph']
        data = NormalizeFeaturesV2()(data)
        data = NormalizeEdgesV2()(data)
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        #x, edge_index, edge_attr, batch = data.x.type(torch.cuda.FloatTensor), data.edge_index.type(torch.cuda.LongTensor), data.edge_attr.type(torch.cuda.FloatTensor), data.batch
        x = F.relu(self.conv1(x, edge_index)) # 9111*128
        x, edge_index, edge_attr, batch, _, _ = self.pool1(x, edge_index, edge_attr, batch) # x: 1835*128
        x1 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1) ##by KT. gmp=global_mean_pool, gap=global_max_pool; x1: 32*256

        x = F.relu(self.conv2(x, edge_index)) # x: 1835*128
        x, edge_index, edge_attr, batch, _, _ = self.pool2(x, edge_index, edge_attr, batch) # x: 380*128
        x2 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1) # x2: 32*256

        x = F.relu(self.conv3(x, edge_index)) # x: 380*128
        x, edge_index, edge_attr, batch, _, _ = self.pool3(x, edge_index, edge_attr, batch) # x: 88*128
        x3 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1) # x3: 32*256

        x = x1 + x2 + x3

        x_1 = F.relu(self.lin1(x))
        x_1 = F.dropout(x_1, p=self.dropout_rate, training=self.training)
        features_1 = F.relu(self.lin2(x_1))
        out_1 = self.lin3(features_1)

        x_2 = F.relu(self.lin1_2(x))
        x_2 = F.dropout(x_2, p=self.dropout_rate, training=self.training)
        features_2 = F.relu(self.lin2_2(x_2))
        out_2 = self.lin3_2(features_2)

        if self.act_1 is not None:
            out_1 = self.act_1(out_1)
            out_2 = self.act_2(out_2)

            if isinstance(self.act_1, nn.Sigmoid):
                out_1 = out_1 * self.output_range + self.output_shift

        return features_1, out_1, out_2



############
# Path Model
############
model_urls = {
    'vgg11': 'https://download.pytorch.org/models/vgg11-bbd30ac9.pth',
    'vgg13': 'https://download.pytorch.org/models/vgg13-c768596a.pth',
    'vgg16': 'https://download.pytorch.org/models/vgg16-397923af.pth',
    'vgg19': 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth',
    'vgg11_bn': 'https://download.pytorch.org/models/vgg11_bn-6002323d.pth',
    'vgg13_bn': 'https://download.pytorch.org/models/vgg13_bn-abd245e5.pth',
    'vgg16_bn': 'https://download.pytorch.org/models/vgg16_bn-6c64b313.pth',
    'vgg19_bn': 'https://download.pytorch.org/models/vgg19_bn-c79401a0.pth',
}


class PathNet(nn.Module):

    def __init__(self, features, path_dim=32, act_1=None, act_2=None, num_classes_1=1, num_classes_2=2):
        super(PathNet, self).__init__()
        self.features = features

        # self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        # self.classifier_1 = nn.Sequential( ## for VGG
        #     nn.Linear(512 * 7 * 7, 1024), # (512 * 7 * 7, 1024)
        #     nn.ReLU(True),
        #     nn.Dropout(0.25),
        #     nn.Linear(1024, 1024),
        #     nn.ReLU(True),
        #     nn.Dropout(0.25),
        #     nn.Linear(1024, path_dim),
        #     nn.ReLU(True),
        #     nn.Dropout(0.05)
        # )
        #
        # self.classifier_2 = nn.Sequential(
        #     nn.Linear(512 * 7 * 7, 1024),
        #     nn.ReLU(True),
        #     nn.Dropout(0.25),
        #     nn.Linear(1024, 1024),
        #     nn.ReLU(True),
        #     nn.Dropout(0.25),
        #     nn.Linear(1024, path_dim),
        #     nn.ReLU(True),
        #     nn.Dropout(0.05)
        # )

        self.classifier_1 = nn.Sequential( ## for Resnet
            nn.Linear(1000, 512),
            nn.ReLU(True),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.ReLU(True),
            nn.Dropout(0.25),
            nn.Linear(256, path_dim),
            nn.ReLU(True),
            nn.Dropout(0.05)
        )

        self.classifier_2 = nn.Sequential(
            nn.Linear(1000, 512),
            nn.ReLU(True),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.ReLU(True),
            nn.Dropout(0.25),
            nn.Linear(256, path_dim),
            nn.ReLU(True),
            nn.Dropout(0.05)
        )

        self.linear_1 = nn.Linear(path_dim, num_classes_1)
        self.linear_2 = nn.Linear(path_dim, num_classes_2)
        self.act_1 = act_1
        self.act_2 = act_2

        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

        dfs_freeze(self.features)

    def forward(self, **kwargs):
        x = kwargs['x_path']
        x = self.features(x)
        # x = self.avgpool(x) ### for VGG
        # x = x.view(x.size(0), -1) ### for VGG
        features_1 = self.classifier_1(x)
        features_2 = self.classifier_2(x)

        hazard_1 = self.linear_1(features_1)
        hazard_2 = self.linear_2(features_2)

        if self.act_1 is not None:
            hazard_1 = self.act_1(hazard_1)
            hazard_2 = self.act_2(hazard_2)

            if isinstance(self.act_1, nn.Sigmoid):
                hazard_1 = hazard_1 * self.output_range + self.output_shift

        return x, features_1, features_2, hazard_1, hazard_2


def make_layers(cfg, batch_norm=False):
    layers = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)


cfgs = {
    'A': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'B': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'E': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}



def get_vgg(arch='vgg19_bn', cfg='E', act_1=None, act_2=None, batch_norm=True, label_dim_1=1, label_dim_2=1, pretrained=True, progress=True, **kwargs):
    resnet = torch.hub.load('pytorch/vision:v0.6.0', 'resnet152', pretrained=True)
    model = PathNet(resnet, act_1=act_1, act_2=act_2, num_classes_1=label_dim_1,num_classes_2=label_dim_2, **kwargs)

    # model = PathNet(make_layers(cfgs[cfg], batch_norm=batch_norm), act_1=act_1, act_2=act_2, num_classes_1=label_dim_1,num_classes_2=label_dim_2, **kwargs)
    # if pretrained:
    #     pretrained_dict = load_state_dict_from_url(model_urls[arch], progress=progress)
    #
    #     for key in list(pretrained_dict.keys()):
    #         if 'classifier' in key: pretrained_dict.pop(key)
    #
    #     model.load_state_dict(pretrained_dict, strict=False)
    #     print("Initializing Path Weights")

    return model



##############################################################################
# Graph + Omic
##############################################################################
class GraphomicNet(nn.Module):
    def __init__(self, opt, act, k):
        super(GraphomicNet, self).__init__()
        self.grph_net = GraphNet(grph_dim=opt.grph_dim, dropout_rate=opt.dropout_rate, use_edges=1, pooling_ratio=0.20, label_dim=opt.label_dim, init_max=False)
        self.omic_net = MaxNet(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act=act, label_dim=opt.label_dim, init_max=False)
        # self.omic_net = SGCN(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act=act, label_dim=opt.label_dim, init_max=False)

        if k is not None:
            pt_fname = '_%d.pt' % k
            best_grph_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'graph', 'graph'+pt_fname), map_location=torch.device('cpu'))
            best_omic_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'omic_10673', 'omic_10673'+pt_fname), map_location=torch.device('cpu'))
            # best_omic_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'omic_sgcn', 'omic_sgcn'+pt_fname), map_location=torch.device('cpu'))
            self.grph_net.load_state_dict(best_grph_ckpt['model_state_dict'])
            self.omic_net.load_state_dict(best_omic_ckpt['model_state_dict'])
            # print("Loading Models:\n", os.path.join(opt.checkpoints_dir, opt.exp_name, 'graph', 'graph'+pt_fname), "\n", os.path.join(opt.checkpoints_dir, opt.exp_name, 'omic', 'omic'+pt_fname))

        self.fusion = define_bifusion(fusion_type=opt.fusion_type, skip=opt.skip, use_bilinear=opt.use_bilinear, gate1=opt.grph_gate, gate2=opt.omic_gate, dim1=opt.grph_dim, dim2=opt.omic_dim, scale_dim1=opt.grph_scale, scale_dim2=opt.omic_scale, mmhid=opt.mmhid, dropout_rate=opt.dropout_rate)
        self.classifier = nn.Sequential(nn.Linear(opt.mmhid, opt.label_dim))
        self.act = act

        dfs_freeze(self.grph_net)
        dfs_freeze(self.omic_net)
        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        grph_vec, _ = self.grph_net(x_grph=kwargs['x_grph'])
        omic_vec, _ = self.omic_net(x_omic=kwargs['x_omic'], gene_adj=kwargs['gene_adj'])
        features = self.fusion(grph_vec, omic_vec)
        hazard = self.classifier(features)
        if self.act is not None:
            hazard = self.act(hazard)

            if isinstance(self.act, nn.Sigmoid):
                hazard = hazard * self.output_range + self.output_shift

        return features, hazard

    def __hasattr__(self, name):
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters:
                return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers:
                return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules:
                return True
        return False


##############################################################################
# Path + Omic
##############################################################################
class PathomicNet(nn.Module):
    def __init__(self, opt, act_1, act_2, k):
        super(PathomicNet, self).__init__()

        self.path_net = get_vgg(path_dim=opt.path_dim, act_1=act_1, act_2=act_2, label_dim_1=opt.label_dim_1, label_dim_2=opt.label_dim_2) # add by KT
        self.omic_net = SGCN(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act_1=act_1, act_2=act_2, label_dim_1=opt.label_dim_1, label_dim_2=opt.label_dim_2, init_max=False)
        # self.omic_net = MaxNet(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act_1=act_1,act_2=act_2, label_dim_1=opt.label_dim_1, label_dim_2=opt.label_dim_2, init_max=True)

        if k is not None:
            pt_fname = '_%d.pt' % k
            best_path_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, "Good/SM", 'path_resnet152_surv_grad_JT', 'path_resnet152_surv_grad_JT' + pt_fname),map_location=torch.device('cpu')) # add by KT
            self.path_net.load_state_dict(best_path_ckpt['model_state_dict']) #add by KT
            best_omic_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, "Good/SM", 'omic_sgcn_surv_grade_JT', 'omic_sgcn_surv_grade_JT'+pt_fname), map_location=torch.device('cpu'))
            self.omic_net.load_state_dict(best_omic_ckpt['model_state_dict'])

        self.fnn_omic = nn.Sequential(nn.Linear(10673, 1000), nn.ReLU())
        # self.fnn_path = nn.Sequential(nn.Linear(25088, 1000), nn.ReLU())

        self.fnn_omic_path = nn.Sequential(nn.Linear(2000, 512), nn.ReLU(),
                                 nn.Linear(512, 256), nn.ReLU(),
                                 nn.Linear(256, 32), nn.ReLU())

        self.classifier_1 = nn.Sequential(nn.Linear(32, 16), nn.ReLU(),
                                          nn.Linear(16, opt.label_dim_1))
        self.classifier_2 = nn.Sequential(nn.Linear(32, 16), nn.ReLU(),
                                          nn.Linear(16, opt.label_dim_2))

        ### 1
        # self.fnn_path_surv = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
        # self.fnn_path_grad = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
        # self.fnn_omic_surv = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
        # self.fnn_omic_grad = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
        ### EOF

        # ### FNN + CAT
        # self.classifier_1 = nn.Sequential(nn.Linear(32, opt.label_dim_1))
        # self.classifier_2 = nn.Sequential(nn.Linear(32, opt.label_dim_2))
        # ### EOF

        # ### FNN + Autoweight
        # self.classifier_path = nn.Sequential(nn.Linear(16, opt.label_dim))
        # self.classifier_omic = nn.Sequential(nn.Linear(16, opt.label_dim))
        # self.weight_path = Parameter(torch.FloatTensor([1]), requires_grad=False)
        # self.weight_omic = Parameter(torch.FloatTensor([1]), requires_grad=False)
        # ### EOF

        # ### FNN + Biaffine
        # self.W1 = Parameter(torch.rand((16,16)), requires_grad=True)
        # self.W2 = Parameter(torch.rand((16,16)), requires_grad=True)
        # self.classifier = nn.Sequential(nn.Linear(16, opt.label_dim))
        # ###
        # self.fusion = define_bifusion(fusion_type=opt.fusion_type, skip=opt.skip, use_bilinear=opt.use_bilinear, gate1=opt.path_gate, gate2=opt.omic_gate, dim1=opt.path_dim, dim2=opt.omic_dim, scale_dim1=opt.path_scale, scale_dim2=opt.omic_scale, mmhid=opt.mmhid, dropout_rate=opt.dropout_rate)
        # self.classifier = nn.Sequential(nn.Linear(64, opt.label_dim_1))
        # self.classifier_2 = nn.Sequential(nn.Linear(64, opt.label_dim_2))
        self.act_1 = act_1
        self.act_2 = act_2

        # dfs_freeze(self.path_net)
        dfs_freeze(self.omic_net)

        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        path_x, path_vec_surv, path_vec_grad, _, _ = self.path_net(x_path = kwargs['x_path']) #add by KT
        omic_x, omic_vec_surv, omic_vec_grad, _, _ = self.omic_net(x_omic=kwargs['x_omic'], gene_adj=kwargs['gene_adj'])
        # path_x = self.path_net(x_path = kwargs['x_path']) #add by KT
        # omic_x = self.omic_net(x_omic=kwargs['x_omic'], gene_adj=kwargs['gene_adj'])

        # ### CAT
        # features = torch.cat((path_vec_surv, omic_vec_surv), axis=1)
        # hazard_1 = self.classifier(features)
        # ###EOF

        ### PF
        # features = self.fusion(path_vec_grad, omic_vec_grad)
        # hazard_2 = self.classifier(features)
        ###
        # ### 2
        omic_vec = self.fnn_omic(omic_x)
        # path_vec = self.fnn_path(path_x)
        features = torch.cat((path_x, omic_vec), axis=1)
        features = self.fnn_omic_path(features)
        hazard_1 = self.classifier_1(features)
        hazard_2 = self.classifier_2(features)
        # ###

        ### 1
        # path_vec_surv = self.fnn_path_surv(path_vec_surv)
        # omic_vec_surv = self.fnn_omic_surv(omic_vec_surv)
        # features_1 = torch.cat((path_vec_surv, omic_vec_surv), axis=1)
        # hazard_1 = self.classifier_1(features_1)
        #
        # path_vec_grad = self.fnn_path_surv(path_vec_grad)
        # omic_vec_grad = self.fnn_omic_surv(omic_vec_grad)
        # features_2 = torch.cat((path_vec_grad, omic_vec_grad), axis=1)
        # hazard_2 = self.classifier_2(features_2)
        ### EOF

        # path_vec = self.fnn_path(path_low_vec)
        # omic_vec_low = self.fnn_omic(omic_vec_low)
        # features_low = torch.cat((path_vec_low, omic_vec_low), axis=1)
        # vec = self.fnn_omic_path(features_low)
        # features_high = torch.cat((omic_vec_high, path_vec_high, vec), axis=1)
        # hazard_1 = self.classifier_1(features_high)
        # hazard_2 = self.classifier_2(vec)


        # path_surv_vec = self.fnn_path_surv(path_surv_vec)
        # path_grad_vec = self.fnn_path_grad(path_grad_vec)
        # omic_surv_vec = self.fnn_omic_surv(omic_surv_vec)
        # omic_grad_vec = self.fnn_omic_grad(omic_grad_vec)
        #
        # features_1 = torch.cat((path_surv_vec, omic_surv_vec), axis=1)
        # hazard_1 = self.classifier_1(features_1)
        # features_2 = torch.cat((path_grad_vec, omic_grad_vec), axis=1)
        # hazard_2 = self.classifier_2(features_2)




        # ### FNN + Autoweight
        # hazard_path = self.classifier_path(path_vec)
        # hazard_omic = self.classifier_omic(omic_vec)
        # hazard = self.weight_path * hazard_path + self.weight_omic * hazard_omic
        # ###EOF

        # ### FNN + Biaffine
        # a1 = torch.softmax(torch.mm(torch.mm(path_vec, self.W1), omic_vec.T), dim=1)
        # a2 = torch.softmax(torch.mm(torch.mm(omic_vec, self.W2), path_vec.T), dim=1)
        # path_vec_new = torch.mm(a1, omic_vec)
        # omic_vec_new = torch.mm(a2, path_vec)
        # # hazard = self.classifier(omic_vec+omic_vec_new)
        # hazard = self.classifier(path_vec+path_vec_new)
        # ###

        if self.act_1 is not None:
            hazard_1 = self.act_1(hazard_1)
            hazard_2 = self.act_2(hazard_2)

            if isinstance(self.act_1, nn.Sigmoid):
                hazard_1 = hazard_1 * self.output_range + self.output_shift

        return 0, 0, hazard_1, hazard_2

    def __hasattr__(self, name):
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters:
                return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers:
                return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules:
                return True
        return False



##############################################################################
# Path + Omic + AE
##############################################################################
class PathomicNet_AE(nn.Module):
    def __init__(self, opt, act, k):
        super(PathomicNet_AE, self).__init__()

        self.path_net = get_vgg(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim) # add by KT
        self.omic_net = SGCN(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate,
                             act=act, label_dim=opt.label_dim, init_max=False)

        if k is not None:
            pt_fname = '_%d.pt' % k
            best_path_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'path', 'path' + pt_fname),map_location=torch.device('cpu')) # add by KT
            self.path_net.load_state_dict(best_path_ckpt['model_state_dict']) #add by KT
            best_omic_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'omic_sgcn', 'omic_sgcn'+pt_fname), map_location=torch.device('cpu'))
            self.omic_net.load_state_dict(best_omic_ckpt['model_state_dict'])

        dfs_freeze(self.omic_net)

        self.layer_path = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
        self.layer_omic = nn.Sequential(nn.Linear(32, 16), nn.ReLU())


        self.classifier = nn.Linear(16, opt.label_dim)

        self.act = act

        self.W1 = Parameter(torch.rand((16,16)), requires_grad=True)
        self.W2 = Parameter(torch.rand((16,16)), requires_grad=True)

        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        path_vec, _ = self.path_net(x_path = kwargs['x_path']) #add by KT
        omic_vec, _ = self.omic_net(x_omic = kwargs['x_omic'], gene_adj=kwargs['gene_adj']) #add by KT

        path_vec = self.layer_path(path_vec)
        omic_vec = self.layer_omic(omic_vec)

        a1 = torch.softmax(torch.mm(torch.mm(path_vec, self.W1), omic_vec.T), dim=1)
        a2 = torch.softmax(torch.mm(torch.mm(omic_vec, self.W2), path_vec.T), dim=1)

        path_vec_new = torch.mm(a1, omic_vec)
        omic_vec_new = torch.mm(a2, path_vec)

        hazard = self.classifier(omic_vec+omic_vec_new)

        if self.act is not None:
            hazard = self.act(hazard)

            if isinstance(self.act, nn.Sigmoid):
                hazard = hazard * self.output_range + self.output_shift

        return 0, 0, hazard

    def __hasattr__(self, name):
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters:
                return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers:
                return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules:
                return True
        return False

#############################################################################
# Path + Graph + Omic
##############################################################################

def cal_A(x):
    ## SNF
    if x[0].shape[0] == 1:
        A=np.ones((1,1))
    else:
        A1, A2, A3 = snf.make_affinity(x, metric='cosine', K=20) #N_i
        if np.isnan(A1).any():
            A1 = np.eye(A1.shape[0], A1.shape[1])
        if np.isnan(A2).any():
            A2 = np.eye(A2.shape[0], A2.shape[1])
        if np.isnan(A3).any():
            A3 = np.eye(A3.shape[0], A3.shape[1])
        A = snf.snf([A1, A2, A3], K=2)
    return torch.FloatTensor(A).to(0)

class PathgraphomicNet(nn.Module):
    def __init__(self, opt, act_1, act_2, k):
        super(PathgraphomicNet, self).__init__()
        self.path_net = get_vgg(path_dim=opt.path_dim, act=act_1, label_dim=opt.label_dim_1)  # add by KT
        self.grph_net = GraphNet(grph_dim=opt.grph_dim, dropout_rate=opt.dropout_rate, use_edges=1, pooling_ratio=0.20, label_dim=opt.label_dim_1, init_max=False)
        # self.omic_net = MaxNet(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act=act, label_dim=opt.label_dim, init_max=False)
        self.omic_net = SGCN(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act=act_1, label_dim=opt.label_dim_1, init_max=False)

        if k is not None:
            pt_fname = '_%d.pt' % k
            best_path_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'path', 'path'+pt_fname), map_location=torch.device('cpu'))# add by KT
            best_grph_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'graph', 'graph'+pt_fname), map_location=torch.device('cpu'))
            # best_omic_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'omic', 'omic'+pt_fname), map_location=torch.device('cpu'))
            best_omic_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'omic_sgcn', 'omic_sgcn'+pt_fname), map_location=torch.device('cpu'))
            self.path_net.load_state_dict(best_path_ckpt['model_state_dict'])# add by KT
            self.grph_net.load_state_dict(best_grph_ckpt['model_state_dict'])
            self.omic_net.load_state_dict(best_omic_ckpt['model_state_dict'])

        self.layer = nn.Sequential(nn.Linear(98, 98), nn.ReLU(),
                                   nn.Linear(98, 98), nn.ReLU())
        self.classifier_surv = nn.Sequential(nn.Linear(98, 32), nn.ReLU(),
                                             nn.Linear(32, opt.label_dim_1))
        self.classifier_grad = nn.Sequential(nn.Linear(98, 32), nn.ReLU(),
                                             nn.Linear(32, opt.label_dim_2))


        # self.fusion = define_trifusion(opt=opt, act=act, k=k)
        # self.classifier = nn.Sequential(nn.Linear(opt.mmhid, opt.label_dim))
        # self.layer_path = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
        # self.layer_grph = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
        # self.layer_omic = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
        #
        # self.classifier_path = nn.Linear(16, opt.label_dim)
        # self.classifier_grph = nn.Linear(16, opt.label_dim)
        # self.classifier_omic = nn.Linear(16, opt.label_dim)

        # self.classifier = nn.Linear(48, opt.label_dim)

        # self.weight_path = nn.Parameter(torch.FloatTensor([1]), requires_grad=True)
        # self.weight_grph = nn.Parameter(torch.FloatTensor([1]), requires_grad=True)
        # self.weight_omic = nn.Parameter(torch.FloatTensor([1]), requires_grad=True)

        self.act_1 = act_1
        self.act_2 = act_2
        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        path_vec, _ = self.path_net(x_path=kwargs['x_path']) # add by KT
        grph_vec, _ = self.grph_net(x_grph=kwargs['x_grph']) # add by KT
        omic_vec, _ = self.omic_net(x_omic=kwargs['x_omic'], gene_adj=kwargs['gene_adj'])
        clin = kwargs['clin']
        features = torch.cat((path_vec, grph_vec, omic_vec, clin), axis=1)
        features = self.layer(features)
        hazard_surv = self.classifier_surv(features)
        hazard_grad = self.classifier_grad(features)


        # x_path_h = self.layer_path(path_vec)
        # x_grph_h = self.layer_grph(grph_vec)
        # x_omic_h = self.layer_omic(omic_vec)
        #
        # hazard_path = self.classifier_path(x_path_h)
        # hazard_grph = self.classifier_grph(x_grph_h)
        # hazard_omic = self.classifier_omic(x_omic_h)
        #
        # hazard = self.weight_path * hazard_path + self.weight_grph * hazard_grph + self.weight_omic * hazard_omic

        ### FNN
        # path_vec = self.layer_path(path_vec)
        # grph_vec = self.layer_grph(grph_vec)
        # omic_vec = self.layer_omic(omic_vec)
        ### End of FNN

        # ### Prediction
        # hazard_path = self.classifier_path(path_vec)
        # hazard_grph = self.classifier_grph(grph_vec)
        # hazard_omic = self.classifier_omic(omic_vec)
        # ### End of Prediction

        # hazard = self.weight_path * hazard_path + self.weight_grph * hazard_grph + self.weight_omic * hazard_omic

        ### SNF
        # features = self.fusion(path_vec, grph_vec, omic_vec)
        # path_vec_a, grph_vec_a, omic_vec_a = path_vec, grph_vec, omic_vec
        # x = [path_vec_a.cpu(), grph_vec_a.cpu(), omic_vec_a.cpu()]
        # A = cal_A(x)
        ### End of SNF

        ###CAT
        # features = torch.cat((path_vec,grph_vec,omic_vec), axis=1)
        ### End of CAT
        # features = torch.mm(A, features)
        # hazard = self.classifier(features)
        if self.act_1 is not None:
            hazard_surv = self.act_1(hazard_surv)
            hazard_grad = self.act_2(hazard_grad)

            if isinstance(self.act_1, nn.Sigmoid):
                hazard_surv = hazard_surv * self.output_range + self.output_shift

        return 0, hazard_surv, hazard_grad

    def __hasattr__(self, name):
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters:
                return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers:
                return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules:
                return True
        return False



##############################################################################
# Ensembling Effects
##############################################################################
class PathgraphNet(nn.Module):
    def __init__(self, opt, act, k):
        super(PathgraphNet, self).__init__()
        self.grph_net = GraphNet(grph_dim=opt.grph_dim, dropout_rate=opt.dropout_rate, use_edges=1, pooling_ratio=0.20, label_dim=opt.label_dim, init_max=False)

        if k is not None:
            pt_fname = '_%d.pt' % k
            best_grph_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'graph', 'graph'+pt_fname), map_location=torch.device('cpu'))
            self.grph_net.load_state_dict(best_grph_ckpt['model_state_dict'])
            print("Loading Models:\n", os.path.join(opt.checkpoints_dir, opt.exp_name, 'graph', 'graph'+pt_fname))

        self.fusion = define_bifusion(fusion_type=opt.fusion_type, skip=opt.skip, use_bilinear=opt.use_bilinear, gate1=opt.path_gate, gate2=opt.grph_gate, dim1=opt.path_dim, dim2=opt.grph_dim, scale_dim1=opt.path_scale, scale_dim2=opt.grph_scale, mmhid=opt.mmhid, dropout_rate=opt.dropout_rate)
        self.classifier = nn.Sequential(nn.Linear(opt.mmhid, opt.label_dim))
        self.act = act

        dfs_freeze(self.grph_net)
        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        path_vec = kwargs['x_path']
        grph_vec, _ = self.grph_net(x_grph=kwargs['x_grph'])
        features = self.fusion(path_vec, grph_vec)
        hazard = self.classifier(features)
        if self.act is not None:
            hazard = self.act(hazard)

            if isinstance(self.act, nn.Sigmoid):
                hazard = hazard * self.output_range + self.output_shift

        return features, hazard

    def __hasattr__(self, name):
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters:
                return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers:
                return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules:
                return True
        return False


class PathpathNet(nn.Module):
    def __init__(self, opt, act, k):
        super(PathpathNet, self).__init__()
        self.fusion = define_bifusion(fusion_type=opt.fusion_type, skip=opt.skip, use_bilinear=opt.use_bilinear, gate1=opt.path_gate, gate2=1-opt.path_gate if opt.path_gate else 0, 
            dim1=opt.path_dim, dim2=opt.path_dim, scale_dim1=opt.path_scale, scale_dim2=opt.path_scale, mmhid=opt.mmhid, dropout_rate=opt.dropout_rate)
        self.classifier = nn.Sequential(nn.Linear(opt.mmhid, opt.label_dim))
        self.act = act
        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        path_vec = kwargs['x_path']
        features = self.fusion(path_vec, path_vec)
        hazard = self.classifier(features)
        if self.act is not None:
            hazard = self.act(hazard)
            if isinstance(self.act, nn.Sigmoid):
                hazard = hazard * self.output_range + self.output_shift
        return features, hazard

    def __hasattr__(self, name):
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters:
                return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers:
                return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules:
                return True
        return False


class GraphgraphNet(nn.Module):
    def __init__(self, opt, act, k):
        super(GraphgraphNet, self).__init__()
        self.grph_net = GraphNet(grph_dim=opt.grph_dim, dropout_rate=opt.dropout_rate, use_edges=1, pooling_ratio=0.20, label_dim=opt.label_dim, init_max=False)
        if k is not None:
            pt_fname = '_%d.pt' % k
            best_grph_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'graph', 'graph'+pt_fname), map_location=torch.device('cpu'))
            self.grph_net.load_state_dict(best_grph_ckpt['model_state_dict'])
            print("Loading Models:\n", os.path.join(opt.checkpoints_dir, opt.exp_name, 'graph', 'graph'+pt_fname))
        self.fusion = define_bifusion(fusion_type=opt.fusion_type, skip=opt.skip, use_bilinear=opt.use_bilinear, gate1=opt.grph_gate, gate2=1-opt.grph_gate if opt.grph_gate else 0, 
            dim1=opt.grph_dim, dim2=opt.grph_dim, scale_dim1=opt.grph_scale, scale_dim2=opt.grph_scale, mmhid=opt.mmhid, dropout_rate=opt.dropout_rate)
        self.classifier = nn.Sequential(nn.Linear(opt.mmhid, opt.label_dim))
        self.act = act
        dfs_freeze(self.grph_net)
        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        grph_vec, _ = self.grph_net(x_grph=kwargs['x_grph'])
        features = self.fusion(grph_vec, grph_vec)
        hazard = self.classifier(features)
        if self.act is not None:
            hazard = self.act(hazard)
            if isinstance(self.act, nn.Sigmoid):
                hazard = hazard * self.output_range + self.output_shift
        return features, hazard

    def __hasattr__(self, name):
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters:
                return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers:
                return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules:
                return True
        return False


class OmicomicNet(nn.Module):
    def __init__(self, opt, act, k):
        super(OmicomicNet, self).__init__()
        self.omic_net = MaxNet(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act=act, label_dim=opt.label_dim, init_max=False)
        if k is not None:
            pt_fname = '_%d.pt' % k
            best_omic_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'omic', 'omic'+pt_fname), map_location=torch.device('cpu'))
            self.omic_net.load_state_dict(best_omic_ckpt['model_state_dict'])
            print("Loading Models:\n", os.path.join(opt.checkpoints_dir, opt.exp_name, 'omic', 'omic'+pt_fname))
        self.fusion = define_bifusion(fusion_type=opt.fusion_type, skip=opt.skip, use_bilinear=opt.use_bilinear, gate1=opt.omic_gate, gate2=1-opt.omic_gate if opt.omic_gate else 0, 
            dim1=opt.omic_dim, dim2=opt.omic_dim, scale_dim1=opt.omic_scale, scale_dim2=opt.omic_scale, mmhid=opt.mmhid, dropout_rate=opt.dropout_rate)
        self.classifier = nn.Sequential(nn.Linear(opt.mmhid, opt.label_dim))
        self.act = act
        dfs_freeze(self.omic_net)
        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        omic_vec, _ = self.omic_net(x_omic=kwargs['x_omic'])
        features = self.fusion(omic_vec, omic_vec)
        hazard = self.classifier(features)
        if self.act is not None:
            hazard = self.act(hazard)
            if isinstance(self.act, nn.Sigmoid):
                hazard = hazard * self.output_range + self.output_shift
        return features, hazard

    def __hasattr__(self, name):
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters:
                return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers:
                return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules:
                return True
        return False

#############################################################################
# embedding for Path + Graph + Omic ## add by KT
##############################################################################
class EmbeddingNet(nn.Module):
    def __init__(self, opt, act, k):
        super(EmbeddingNet, self).__init__()
        self.path_net = get_vgg(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim)  # add by KT
        self.grph_net = GraphNet(grph_dim=opt.grph_dim, dropout_rate=opt.dropout_rate, use_edges=1, pooling_ratio=0.20, label_dim=opt.label_dim, init_max=False)
        # self.omic_net = MaxNet(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act=act, label_dim=opt.label_dim, init_max=False)
        self.omic_net = SGCN(input_dim=opt.input_size_omic, omic_dim=opt.omic_dim, dropout_rate=opt.dropout_rate, act=act, label_dim=opt.label_dim, init_max=False)

        if k is not None:
            pt_fname = '_%d.pt' % k
            best_path_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'path', 'path'+pt_fname), map_location=torch.device('cpu'))# add by KT
            best_grph_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'graph', 'graph'+pt_fname), map_location=torch.device('cpu'))
            best_omic_ckpt = torch.load(os.path.join(opt.checkpoints_dir, opt.exp_name, 'omic_sgcn', 'omic_sgcn'+pt_fname), map_location=torch.device('cpu'))
            self.path_net.load_state_dict(best_path_ckpt['model_state_dict'])# add by KT
            self.grph_net.load_state_dict(best_grph_ckpt['model_state_dict'])
            self.omic_net.load_state_dict(best_omic_ckpt['model_state_dict'])
            print("Loading Models: VGG, GraphNet, SGCN")
        dfs_freeze(self.path_net)
        dfs_freeze(self.grph_net)
        dfs_freeze(self.omic_net)
    def forward(self, **kwargs):
        # path_vec = kwargs['x_path']
        features=[0,0,0]
        features[0], _ = self.path_net(x_path=kwargs['x_path']) # add by KT
        features[1], _ = self.grph_net(x_grph=kwargs['x_grph'])
        features[2], _ = self.omic_net(x_omic=kwargs['x_omic'], gene_adj = kwargs['gene_adj'])

        return features

    def __hasattr__(self, name):
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters:
                return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers:
                return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules:
                return True
        return False

class model_loss_layer(nn.Module):
    def __init__(self):
        super(model_loss_layer, self).__init__()
        self.a1 = nn.init.uniform_(Parameter(torch.Tensor(1)), 0.2, 1)
        self.a2 = nn.init.uniform_(Parameter(torch.Tensor(1)), 0.2, 1)
        self.a3 = nn.init.uniform_(Parameter(torch.Tensor(1)), 0.2, 1)


    def forward(self, loss_cox, loss_nll, loss_reg):
        factor_1 = torch.div(1.0, torch.mul(2.0, self.a1))
        loss_1 = torch.add(torch.mul(factor_1, loss_cox), torch.log(1+self.a1))
        factor_2 = torch.div(1.0, torch.mul(2.0, self.a2))
        loss_2 = torch.add(torch.mul(factor_2, loss_nll), torch.log(1+self.a2))
        factor_3 = torch.div(1.0, torch.mul(2.0, self.a3))
        loss_3 = torch.add(torch.mul(factor_3, loss_reg), torch.log(1+self.a3))
        loss = torch.add(loss_1, torch.add(loss_2,loss_3))
        return loss