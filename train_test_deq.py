"""
    Training and testing of the model with DEQ fusion
"""
##GPU 3##

import os
from re import I
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from mm_model import MMDynamic
import utils

import sys

##修改
import pandas as pd


##统一化处理：复制填充 + 按行展开成一维
def unify_tensor_shape(input_tensor):
	#cnt = 0
    # 获取原始张量的批次大小m和特征维度
    m, feature_dim = input_tensor.shape
    
    # 目标批次大小为256
    target_batch_size = 256
    
    # 计算完整复制的次数
    copies_needed = target_batch_size // m
    
    # 创建一个空列表以存放复制的张量
    tensors_list = []
    print(input_tensor)
    # 完整复制张量所需的次数
    for _ in range(copies_needed):
        tensors_list.append(input_tensor.clone().detach())
    
    # 如果剩余的不足以构成一个完整的m，计算缺少的部分
    remaining = target_batch_size - (copies_needed * m)
    if remaining > 0:
        # 复制剩余部分的张量
        partial_tensor = input_tensor[:remaining, :].clone().detach()
        tensors_list.append(partial_tensor)
    
    # 将所有复制的张量堆叠起来
    unified_tensor = torch.cat(tensors_list, dim=0)
    
    # 压缩成一维张量
    res = unified_tensor.view(-1)
    #print(res, res.shape)
    return res

# 示例使用
# input_tensor = torch.randn(112, 1024)  # 假设m=112
# unified_tensor = unify_tensor_shape(input_tensor)



####
cuda = True if torch.cuda.is_available() else False

import matplotlib.pyplot as plt

def one_hot_tensor(y, num_dim):
    y_onehot = torch.zeros(y.shape[0], num_dim)
    y_onehot.scatter_(1, y.view(-1,1), 1)    
    return y_onehot
'''
def prepare_trte_data(data_folder, use_view=['mrna', 'dna', 'mirna']):
    num_view = len(use_view)
    assert num_view > 0, 'no modality included!'
    view_ids = {'mrna': 1, 'dna': 2, 'mirna': 3}
    labels_tr = np.loadtxt(os.path.join(data_folder, "labels_tr.csv"), delimiter=',')
    labels_te = np.loadtxt(os.path.join(data_folder, "labels_te.csv"), delimiter=',')
    labels_tr = labels_tr.astype(int)
    labels_te = labels_te.astype(int)
    data_tr_list = []
    data_te_list = []
    for i in [view_ids[view] for view in use_view]:
        data_tr_list.append(np.loadtxt(os.path.join(data_folder, str(i)+"_tr.csv"), delimiter=','))
        data_te_list.append(np.loadtxt(os.path.join(data_folder, str(i)+"_te.csv"), delimiter=','))
    
    eps = 1e-10
    X_train_min = [np.min(data_tr_list[i], axis=0, keepdims=True) for i in range(len(data_tr_list))]
    data_tr_list = [data_tr_list[i] - np.tile(X_train_min[i], [data_tr_list[i].shape[0], 1]) for i in range(len(data_tr_list))]
    data_te_list = [data_te_list[i] - np.tile(X_train_min[i], [data_te_list[i].shape[0], 1]) for i in range(len(data_tr_list))]
    X_train_max = [np.max(data_tr_list[i], axis=0, keepdims=True) + eps for i in range(len(data_tr_list))]
    data_tr_list = [data_tr_list[i] / np.tile(X_train_max[i], [data_tr_list[i].shape[0], 1]) for i in range(len(data_tr_list))]
    data_te_list = [data_te_list[i] / np.tile(X_train_max[i], [data_te_list[i].shape[0], 1]) for i in range(len(data_tr_list))]

    num_tr = data_tr_list[0].shape[0]
    num_te = data_te_list[0].shape[0]
    data_mat_list = []
    for i in range(num_view):
        data_mat_list.append(np.concatenate((data_tr_list[i], data_te_list[i]), axis=0))
    data_tensor_list = []
    for i in range(len(data_mat_list)):
        data_tensor_list.append(torch.FloatTensor(data_mat_list[i]))
        if cuda:
            data_tensor_list[i] = data_tensor_list[i].cuda()
    idx_dict = {}
    idx_dict["tr"] = list(range(num_tr))
    idx_dict["te"] = list(range(num_tr, (num_tr+num_te)))
    data_train_list = []
    data_all_list = []
    data_test_list = []
    for i in range(len(data_tensor_list)):
        data_train_list.append(data_tensor_list[i][idx_dict["tr"]].clone())
        data_all_list.append(torch.cat((data_tensor_list[i][idx_dict["tr"]].clone(),
                                       data_tensor_list[i][idx_dict["te"]].clone()),0))
        data_test_list.append(data_tensor_list[i][idx_dict["te"]].clone())
    labels = np.concatenate((labels_tr, labels_te))
    return data_train_list, data_test_list, idx_dict, labels
'''
def load_gene_data(info_df, patient_ids, data_dir, gene_data_col_idx):
    
    #patient_data = info_df[info_df['case_id'].isin(patient_ids)] #tcga
    patient_data = info_df[info_df['slide_id'].isin(patient_ids)]
    # 假设基因数据从第11列开始，标签在'grade'列
    gene_data = patient_data.iloc[:, gene_data_col_idx].values
    # 将 NumPy 数组转换为 torch.FloatTensor
    gene_data_tensor = torch.tensor(gene_data, dtype=torch.float32)
    #将tensor移动到GPU上
    # 假设 gene_data_tensor 是一个 CPU 上的张量
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 获取默认设备
    gene_data_tensor = gene_data_tensor.to(device)  # 将张量移动到指定设备
    #print(type(gene_data))
    #os._exit()
    #gene_data_tensors = []
    return gene_data_tensor
#new version

def load_image_data(info_df, data_dir, patient_ids, slide_id_col, feature_dir):
    image_data = []
    #patient_data = info_df[info_df['case_id'].isin(patient_ids)] #tcga
    patient_data = info_df[info_df['slide_id'].isin(patient_ids)]
    #feature_dir = "/home/yinwendong/DEQFusion/experiments/BRCA/features/tcga-gbmlgg/mcat_path_features/"
    #feature_dir = "/home/yinwendong/DEQFusion/experiments/BRCA/features/tcga-brca/mcat_fuse_features/"
    #patient_ids_df = patient_ids.to_frame()
    cnt = 1
    for index, row in patient_data.iterrows():
		#取slide_id值
        #print(row["case_id"])
        #slide_id = row[slide_id_col]
        case_id = row["case_id"]
        slide_id = row[slide_id_col]
        #print(index, case_id)
        #matching_row = info_df[info_df['case_id'] == patient_id]
        #print(matching_row)
        #slide_id = matching_row[slide_id_col].values[0]
        pt_file = os.path.join(feature_dir, f'{slide_id}.pt')
        #print(pt_file)
        #print(cnt)
        #print(pt_file)
        #sys.exit()
        
        if os.path.exists(pt_file):
            #features = torch.from_numpy(torch.load(pt_file))
            features = torch.load(pt_file)
            #print(case_id)
            if features is None: print(f"{case_id} is Nonetype!")
            #print(features.shape)
            #features = features[:1, :].view(-1)
            #features = features[:1, :].view(-1)
            
            #将kirc 27 * 1024 的特征张量压平
            '''
            if features.shape[0] == 27:
            # 如果形状是(27, 10)，直接展平
                features = features.view(-1)
            elif features.shape[0] == 54:
                # 如果形状是(54, 10)，取前27行并展平
                features = features[:27, :].view(-1)
            else:
                raise ValueError("张量的形状不是预期的(27, 10)或(54, 10)") 
            '''
            image_data.append(features)
            #统一图像数据的形状并展开成一维
            #print(type(features))
            #unified_features = unify_tensor_shape(features)
            #print("hello")
            #print(features.shape)
            #sys.exit()
				
            #print(type(features))
            #break
            #image_data.append(unified_features)
            cnt += 1
            #pass
        else:
            print(f"File {pt_file} not found. Skipping slide {slide_id}.")
        #print("/n")
    #sys.exit()
    #print("hello")
    #for t in image_data: print(t.shape)
    #print(feature_dir)
    #print(len(image_data))
    #sys.exit()
    image_data_tensor = torch.stack(image_data).squeeze()
    # 假设 gene_data_tensor 是一个 CPU 上的张量
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 获取默认设备
    image_data_tensor = image_data_tensor.to(device)  # 将张量移动到指定设备
    #print(image_data_tensor.shape)
    #sys.exit()
    return image_data_tensor

def prepare_trte_data_1(data_dir, info_csv_path, split_csv_path, omic_dir, image_dir):
    split_df = pd.read_csv(split_csv_path)
    train_ids = split_df['train'].drop_duplicates()
    #val_ids = split_df['val'].drop_duplicates()
    test_ids = split_df['test'].drop_duplicates()

    info_df = pd.read_csv(info_csv_path)

    # 乳腺癌：基因数据从第11列（下标为10）开始，脑癌：基因数据从第12列（下标为11）开始，肾癌：从第8列（下标为7）
    gene_data_col_idx = slice(7, None)
    slide_id_col = 'slide_id'  # 根据实际情况调整

    # 载入组学数据
    gene_data_tr = load_gene_data(info_df, train_ids, data_dir, gene_data_col_idx)
    #gene_data_val = load_gene_data(info_df, val_ids, data_dir, gene_data_col_idx)
    gene_data_te = load_gene_data(info_df, test_ids, data_dir, gene_data_col_idx)
    
    #载入mcat基因组学特征
    #gene_data_tr = load_image_data(info_df, data_dir, train_ids, slide_id_col, omic_dir)
    #gene_data_te = load_image_data(info_df, data_dir, test_ids, slide_id_col, omic_dir)

    # 载入图像特征数据
    image_data_tr = load_image_data(info_df, data_dir, train_ids, slide_id_col, image_dir)
    #image_data_val = load_image_data(info_df, data_dir, val_ids, slide_id_col)
    image_data_te = load_image_data(info_df, data_dir, test_ids, slide_id_col, image_dir)

    # 载入标签数据
    labels_tr = info_df[info_df['case_id'].isin(train_ids)]['grade'].values
    #labels_tr -= 2 ##gbmlgg/brca:将grade值向左偏移两个单位使其取值从0开始
    labels_tr -= 1 ##kirc:将grade值向左偏移一个单位使其取值从0开始
    #labels_val = info_df[info_df['case_id'].isin(val_ids)]['grade'].values
    #labels_val -= 2
    labels_te = info_df[info_df['case_id'].isin(test_ids)]['grade'].values
    #labels_te -= 2
    labels_te -= 1 ##将grade值向左偏移一个单位使其取值从0开始

    # 将训练集、验证集和测试集的标签合并
    #labels = np.concatenate((labels_tr, labels_val, labels_te))
	#合并训练集和测试集的标签
    labels = np.concatenate((labels_tr, labels_te))
    # 创建索引字典
    '''
    带val
    idx_dict = {
        "tr": list(range(len(train_ids))),
        "val": list(range(len(train_ids), len(train_ids) + len(val_ids))),
        "te": list(range(len(train_ids) + len(val_ids), len(train_ids) + len(val_ids) + len(test_ids)))
    }
    '''
    idx_dict = {
        "tr": list(range(len(labels_tr))),
        "te": list(range(len(labels_tr), len(labels_tr) + len(labels_te)))
    }
    #print(f"size of labels_tr : {len(labels_tr)}, size of labels_te : {len(labels_te)}")
    #print(f"size of train_ids : {len(train_ids)}, size of test_ids : {len(test_ids)}")
    #print()
    
    # 将基因数据和图像数据合并为一个列表
    
    #data_train_list = [gene_data_tr, image_data_tr]
    #data_val_list = [gene_data_val.tolist() + image_data_val]
    #data_test_list = [gene_data_te, image_data_te]
    
    #纯基因组学数据
    data_train_list = [gene_data_tr]
    data_test_list = [gene_data_te]
    #return data_train_list, data_val_list, data_test_list, idx_dict, labels
    return data_train_list, data_test_list, idx_dict, labels

def prepare_trte_data_2(data_dir, info_csv_path, split_csv_path, omic_dir, image_dir):
    split_df = pd.read_csv(split_csv_path)
    train_ids = split_df['train'].drop_duplicates()
    #val_ids = split_df['val'].drop_duplicates()
    test_ids = split_df['test'].drop_duplicates()

    info_df = pd.read_csv(info_csv_path)
    # 胃癌：临床数据从第5列（下标为4）开始
    clinical_data_col_idx = slice(4, None)
    slide_id_col = 'slide_id'  # 根据实际情况调整

    #载入临床数据
    clinical_data_tr = load_gene_data(info_df, train_ids, data_dir, clinical_data_col_idx)
    #gene_data_val = load_gene_data(info_df, val_ids, data_dir, gene_data_col_idx)
    clinical_data_te = load_gene_data(info_df, test_ids, data_dir, clinical_data_col_idx)
    

    # 载入slide图像特征数据
    slide_dir = os.path.join(image_dir, "GC_svs")
    slide_data_tr = load_image_data(info_df, data_dir, train_ids, 'slide_id', slide_dir)
    #image_data_val = load_image_data(info_df, data_dir, val_ids, slide_id_col)
    slide_data_te = load_image_data(info_df, data_dir, test_ids, 'slide_id', slide_dir)

    # 载入ct图像特征数据
    ct_dir = os.path.join(image_dir, "GC_dcm")
    ct_data_tr = load_image_data(info_df, data_dir, train_ids, 'ct_id', ct_dir)
    #ct_data_val = load_image_data(info_df, data_dir, val_ids, 'ct_id', ct_dir)
    ct_data_te = load_image_data(info_df, data_dir, test_ids, 'ct_id', ct_dir)

    # 载入标签数据
    labels_tr = info_df[info_df['slide_id'].isin(train_ids)]['label'].values
    labels_te = info_df[info_df['slide_id'].isin(test_ids)]['label'].values

	#合并训练集和测试集的标签
    labels = np.concatenate((labels_tr, labels_te))
    # 创建索引字典
    idx_dict = {
        "tr": list(range(len(labels_tr))),
        "te": list(range(len(labels_tr), len(labels_tr) + len(labels_te)))
    }
    #print(f"size of labels_tr : {len(labels_tr)}, size of labels_te : {len(labels_te)}")
    #print(f"size of train_ids : {len(train_ids)}, size of test_ids : {len(test_ids)}")
    #print()
    
    #双模态
    data_train_list = [slide_data_tr, ct_data_tr]
    #data_val_list = [gene_data_val.tolist() + image_data_val]
    data_test_list = [slide_data_te, ct_data_te]
    # 三模态
    #data_train_list = [slide_data_tr, ct_data_tr, clinical_data_tr]
    #data_val_list = [gene_data_val.tolist() + image_data_val]
    #data_test_list = [slide_data_te, ct_data_te, clinical_data_te]
    
    #纯基因组学数据
    #data_train_list = [gene_data_tr]
    #data_test_list = [gene_data_te]
    #return data_train_list, data_val_list, data_test_list, idx_dict, labels
    return data_train_list, data_test_list, idx_dict, labels


####
def train_epoch(data_list, label, model, optimizer, lr_schedule_values, epoch):
    # Using cosine scheduler
    if lr_schedule_values is not None: #or wd_schedule_values is not None and data_iter_step % update_freq == 0:
        for i, param_group in enumerate(optimizer.param_groups):
            if lr_schedule_values is not None:
                param_group["lr"] = lr_schedule_values[epoch]
#             if wd_schedule_values is not None and param_group["weight_decay"] > 0:
#                 param_group["weight_decay"] = wd_schedule_values[it]
    
    model.train()
    optimizer.zero_grad()
    loss, _, loss_dict, trace = model(data_list, label)
    print('\r'+str([f'{k}: {v:.5f}' for k, v in loss_dict.items()]), end='')
    loss = torch.mean(loss)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 30)
#     total_norm = 0
#     for p in model.parameters():
#         param_norm = p.grad.detach().data.norm(2)
#         total_norm += param_norm.item() ** 2
#     total_norm = total_norm ** 0.5
#     print(total_norm)
    optimizer.step()
#     return trace


def test_epoch(data_list, model):
    model.eval()
    with torch.no_grad():
        logit, trace = model.infer(data_list)
        prob = F.softmax(logit, dim=1).data.cpu().numpy()
    return prob, trace['rel_trace'], logit

def save_checkpoint(model, checkpoint_path, filename="checkpoint.pt"):
    os.makedirs(checkpoint_path, exist_ok=True)
    filename = os.path.join(checkpoint_path, filename)
    torch.save(model, filename)


def load_checkpoint(model, path):
    best_checkpoint = torch.load(path)
    model.load_state_dict(best_checkpoint, strict=False)


def train(data_folder, modelpath, args, i):
	#result_path = "/home/yinwendong/DEQFusion/experiments/BRCA/result.xlsx"
    #test_inverval = 50
    test_inverval = 1
    testonly = args.mode == 'test'
    if 'BRCA' in data_folder:
        hidden_dim = [500]#[500]
        num_epoch = args.train_epoch
        lr = args.learning_rate
        step_size = 500
        #num_class = 5
        #修改后
        #num_class = 3 #brca / gbmlgg
        #num_class = 4 #kirc
        num_class = 2 #GC 
    elif 'ROSMAP' in data_folder:
        hidden_dim = [300]
        num_epoch = 1000
        lr = 1e-4
        step_size = 500
        num_class = 2
    if not args.no_print:
        print(f'hidden dim: {hidden_dim}\tnum of epoch: {num_epoch}\tlearning rate: {lr}\tsolver: {args.solver}\tJacobian loss weight: {args.jacobian_weight}')

    use_view = []
    if args.use_mrna:
        use_view.append('mrna')
    if args.use_dna:
        use_view.append('dna')
    if args.use_mirna:
        use_view.append('mirna')
    if not args.no_print:
        print(f'Using modalities: {use_view}')
    #data_tr_list, data_test_list, trte_idx, labels_trte = prepare_trte_data(data_folder, use_view=use_view)
    ###修改后
    '''
    #brca
    data_dir = "/home/yinwendong/MCAT-master/data/tcga_brca_20x_features/pt_files/"
    info_csv_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/data_csv/TCGA-BRCA/split_info.csv"
    split_csv_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/splits/tcga_brca/splits_0.csv"
    #result_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/DEQ_results/res_brca_mcat_path_feature.xlsx"
    result_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/DEQ_results/res_brca_omic_grade_ACC.xlsx"
    saved_model_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/saved_model/tcga-brca/"
    saved_model_name = "brca_omic_grade_2024_6_13_ACC.pt"
    image_dir = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/features/tcga-brca/mcat_fuse_features/"
    omic_dir = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/features/tcga-brca/mcat_omic_features/"

    #gbmlgg
    data_dir = "/home/yinwendong/MCAT-master/data/tcga_gbmlgg_20x_features/pt_files/"
    info_csv_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/data_csv/TCGA-GBMLGG/split_info.csv"
    split_csv_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/splits/tcga_gbmlgg/splits_0.csv"
    result_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/DEQ_results/res_gbmlgg_gradefuse__omic_ACC_MSMD.xlsx"
    saved_model_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/saved_model/tcga-gbmlgg/"
    saved_model_name = "gbmlgg_fuse_omic_grade_2024_6_28_ACC_MSMD.pt"
    image_dir = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/features/tcga-gbmlgg/mcat_grade_fuse_features/"
    omic_dir = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/features/tcga-gbmlgg/mcat_grade_omic_features/"
    #kirc
    data_dir = "/home/yinwendong/MCAT-master/data/tcga_gbmlgg_20x_features/pt_files/"
    
    info_csv_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/data_csv/TCGA-KIRC/tot_info_new_filled_2.csv"
    split_csv_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/splits/tcga_kirc/splits_0.csv"
    result_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/DEQ_results/res_kirc_grade_omic_AUC.xlsx"
    saved_model_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/saved_model/tcga-kirc/"
    saved_model_name = "kirc_omic_grade_2024_8_6_AUC.pt"
    image_dir = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/features/tcga-kirc/mcat_path_features/"
    omic_dir = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/features/tcga-kirc/mcat_omic_features/"
    '''
    #GC
    data_dir = "/home/yinwendong/MCAT-master/data/tcga_gbmlgg_20x_features/pt_files/"
    
    info_csv_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/data_csv/GC/tot_info_new.csv"
    split_csv_path = f"/home/wangshijin/projects/DEQFusion/experiments/BRCA/splits/GC/splits_{i}.csv"
    result_path = f"/home/wangshijin/projects/DEQFusion/experiments/BRCA/DEQ_results/res_GC_{i}_ct_slide_CL.xlsx"
    saved_model_path = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/saved_model/GC/"
    saved_model_name = f"GC_grade_2024_10_14_AUC_{i}.pt"
    #saved_model_name = f"GC_grade_2024_10_18_{i}_ct_slide_CL.pt"
    image_dir = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/features/GC/"
    
    omic_dir = "/home/wangshijin/projects/DEQFusion/experiments/BRCA/features/GC/mcat_omic_features/"
    ###
    data_tr_list, data_test_list, trte_idx, labels_trte = prepare_trte_data_2(data_dir, info_csv_path, split_csv_path, omic_dir, image_dir)
    labels_tr_tensor = torch.LongTensor(labels_trte[trte_idx["tr"]])
    #onehot_labels_tr_tensor = one_hot_tensor(labels_tr_tensor, num_class)
    labels_tr_tensor = labels_tr_tensor.cuda()
    #onehot_labels_tr_tensor = onehot_labels_tr_tensor.cuda()
    
    labels_te_tensor = torch.LongTensor(labels_trte[trte_idx["te"]])
    #onehot_labels_te_tensor = one_hot_tensor(labels_te_tensor, num_class)
    labels_te_tensor = labels_te_tensor.cuda()
    #onehot_labels_te_tensor = onehot_labels_te_tensor.cuda()
    #print block
    #print(data_tr_list[1].shape)
    #print(f"labels_tr_tensor.shape: {labels_tr_tensor.shape}")
    #print([x.shape for x in data_tr_list])
    #print()
    dim_list = [x.shape[1] for x in data_tr_list]
    print(dim_list)
    #sys.exit()
    #print(dim_list)
    model = MMDynamic(dim_list, 
                      hidden_dim, 
                      num_class, 
                      dropout=0.5, 
                      jacobian_weight=args.jacobian_weight, 
                      f_thres=args.f_thres, 
                      b_thres=args.b_thres, 
                      stop_mode=args.stop_mode,
                      use_deq=not args.use_default_fuse,
                      deq=not args.no_deq,
                      num_layers=args.num_layers,
                      solver=args.solver)
    #print("Model Architecture:", model)
    model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.2)
    
    # Instantiate cosine scheduler
    lr_schedule_values = utils.cosine_scheduler(
        lr, 1e-8, num_epoch+1, 1,
        warmup_epochs=50, warmup_steps=-1,
    ) if args.cosine_scheduler else None
    
    if testonly:
        #load_checkpoint(model, os.path.join(modelpath, data_folder, f'{args.name}_best.pt'))
        load_checkpoint(model, os.path.join(saved_model_path, saved_model_name))
        te_prob, trace, _ = test_epoch(data_test_list, model)
        if not args.no_print:
            if num_class == 2:
                trte_idx["te"], te_prob[:, 1]
                #draw_roc(labels_trte[trte_idx["te"]], te_prob[:, 1])
                print("Test ACC: {:.5f}".format(accuracy_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))))
                print("Test F1: {:.5f}".format(f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))))
                print("Test AUC: {:.5f}".format(roc_auc_score(labels_trte[trte_idx["te"]], te_prob[:,1])))
            else:
                print("Test ACC: {:.5f}".format(accuracy_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))))
                print("Test F1 weighted: {:.5f}".format(f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1), average='weighted')))
                print("Test F1 macro: {:.5f}".format(f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1), average='macro')))
                print("Test AUC micro: {:.5f}".format(roc_auc_score(labels_trte[trte_idx["te"]], te_prob, multi_class='ovr', average='micro'))) #计算平均 micro AUC值
                print("Test AUC macro: {:.5f}".format(roc_auc_score(labels_trte[trte_idx["te"]], te_prob, multi_class='ovr', average='macro'))) #计算平均 macro AUC值
        best_acc = 0
        best_f1 = 0
        best_wf1 = 0
        best_mf1 = 0
        best_mi_auc = 0
        best_ma_auc = 0
        best_auc = 0
        if num_class == 2:
            return trace, best_acc, best_f1, 0, best_auc, 0, labels_trte[trte_idx["te"]], te_prob[:,1]
        
        return trace, best_acc, best_wf1, best_mf1, best_mi_auc, best_ma_auc, None, None
        #return trace
    else:    
        if not args.no_print:
            print("\nTraining...")
        best_acc = 0
        best_f1 = 0
        best_wf1 = 0
        best_mf1 = 0
        best_mi_auc = 0
        best_ma_auc = 0
        best_auc = 0
        #带存储测试结果的功能的训练代码
        results_list = []

        for epoch in range(num_epoch+1):
            train_epoch(data_tr_list, labels_tr_tensor, model, optimizer, lr_schedule_values, epoch)
            if not args.cosine_scheduler:
                scheduler.step()
            if epoch % test_inverval == 0:
                te_prob, trace, logit = test_epoch(data_test_list, model)
                if not args.no_print:
                    print("\nTest: Epoch {:d}".format(epoch))
                    epoch_result = {'Epoch': epoch}
                    if num_class == 2:
                        print("Test ACC: {:.5f}".format(accuracy_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))))
                        print("Test F1: {:.5f}".format(f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))))
                        print("Test AUC: {:.5f}".format(roc_auc_score(labels_trte[trte_idx["te"]], te_prob[:,1])))
                        epoch_result['Test ACC'] = accuracy_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))
                        epoch_result['Test F1'] = f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))
                        epoch_result['Test AUC'] = roc_auc_score(labels_trte[trte_idx["te"]], te_prob[:,1])
                        
                        acc = accuracy_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))
                        f1 = f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))
                        auc = roc_auc_score(labels_trte[trte_idx["te"]], te_prob[:,1])
                        
                        if auc > best_auc:
                            best_acc = acc
                            best_f1 = f1
                            best_auc = auc
                            save_checkpoint(model.state_dict(), saved_model_path, filename=saved_model_name)
                        if acc > best_acc:
                            best_acc = acc
                    else:
                        print("Test ACC: {:.5f}".format(accuracy_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))))
                        print("Test F1 weighted: {:.5f}".format(f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1), average='weighted')))
                        print("Test F1 macro: {:.5f}".format(f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1), average='macro')))
                        
                        print(f"Unique labels: {np.unique(labels_trte[trte_idx['te']])}")
                        print(f"Number of unique labels: {len(np.unique(labels_trte[trte_idx['te']]))}")
                        print(f"Shape of te_prob: {te_prob.shape}")
                        
                        print("Test AUC micro: {:.5f}".format(roc_auc_score(labels_trte[trte_idx["te"]], te_prob, multi_class='ovr', average='micro')))
                        print("Test AUC macro: {:.5f}".format(roc_auc_score(labels_trte[trte_idx["te"]], te_prob, multi_class='ovr', average='macro')))
                        epoch_result['Test ACC'] = accuracy_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))
                        epoch_result['Test F1 weighted'] = f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1), average='weighted')
                        epoch_result['Test F1 macro'] = f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1), average='macro')
                        epoch_result['Test AUC micro'] = roc_auc_score(labels_trte[trte_idx["te"]], te_prob, multi_class='ovr', average='micro')
                        epoch_result['Test AUC macro'] = roc_auc_score(labels_trte[trte_idx["te"]], te_prob, multi_class='ovr', average='macro')
                        
                        acc = accuracy_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))
                        wf1 = f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1), average='weighted')
                        mf1 = f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1), average='macro')
                        mi_auc = roc_auc_score(labels_trte[trte_idx["te"]], te_prob, multi_class='ovr', average='micro')
                        ma_auc = roc_auc_score(labels_trte[trte_idx["te"]], te_prob, multi_class='ovr', average='macro')
                        
                        if mi_auc > best_mi_auc:
                            best_acc = acc
                            best_wf1 = wf1
                            best_mf1 = mf1
                            best_mi_auc = mi_auc
                            best_ma_auc = ma_auc
                            save_checkpoint(model.state_dict(), saved_model_path, filename=saved_model_name)
                    
                    # 将epoch_result添加到results_list中
                    results_list.append(epoch_result)
        
        # 将results_list转换为DataFrame并保存为Excel文件
        df = pd.DataFrame(results_list)
        df.to_excel(result_path, index=False)
#         save_checkpoint(model.state_dict(), os.path.join(modelpath, data_folder), filename=f'{args.name}.pt')
        if num_class == 2:
            return torch.nn.CrossEntropyLoss(reduction='mean')(logit, labels_te_tensor).cpu().item(), best_acc, best_f1, 0, best_auc, 0, labels_trte[trte_idx["te"]], te_prob[:,1]
        
        return torch.nn.CrossEntropyLoss(reduction='mean')(logit, labels_te_tensor).cpu().item(), best_acc, best_wf1, best_mf1, best_mi_auc, best_ma_auc, None, None
