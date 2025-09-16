##GPU 3##
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
from train_test_deq import train
import argparse
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(description='DEQ Feature Fusion')
    parser.add_argument('-n', '--name', default='checkpoint', type=str, help='Name of the experiment')
    parser.add_argument('--mode', default='train', choices=['train', 'test'], help='Train or test')
    parser.add_argument('-mrna', '--use_mrna', action='store_true', help='Use MRNA Modality')
    parser.add_argument('-dna', '--use_dna', action='store_true', help='Use DNA Modality')
    parser.add_argument('-mirna', '--use_mirna', action='store_true', help='Use MiRNA Modality')
    parser.add_argument('-lr', '--learning_rate', help='Set the learning rate', default=1e-4, type=float)
    parser.add_argument('-e', '--train_epoch', help='Set the training epoch', default=2500, type=int)
    parser.add_argument('--no_deq', action='store_true', help='Do not use DEQ for feature fusion')
    parser.add_argument('--jacobian_weight', default=20, type=float, help='Jacobian loss weight')
    parser.add_argument('--num_layers', default=1, type=int, help='Number of layer steps')
    parser.add_argument('--f_thres', default=55, type=int, help='Threshold for equilibrium solver')
    parser.add_argument('--b_thres', default=56, type=int, help='Threshold for gradient solver')
    parser.add_argument('--stop_mode', default='abs', choices=['abs', 'rel'], help='stop mode for solver')
    parser.add_argument('--cosine_scheduler', action='store_true', help='Use cosine scheduler for learning rate decay')
    parser.add_argument('--use_default_fuse', action='store_true', help='Use default concatenation for feature fusion')
    parser.add_argument('--no_print', action='store_true', help='Do not print results')
    parser.add_argument('--solver', default='anderson', choices=['anderson', 'broyden'], help='Fixed point solver')
    parser.add_argument('--splits_dir', type=str, default='./splits', help='path to how data is split into train and test')
    args = parser.parse_args()
    
    return args

if __name__ == "__main__":
    args = parse_args()
    data_folder = 'BRCA'
    testonly = args.mode == 'test'
    modelpath = './model/'
    accs = []
    mf1s = []
    wf1s = []
    mi_aucs = []
    ma_aucs = []
    traces = []
    if testonly:
        y_true_list, y_scores_list = [], []
        for i in range(0, 5):
            print(f"Test Experiment based on splits {i+1} started")
            splits_folder = '/home/wangshijin/projects/DEQFusion/experiments/BRCA/splits/GC/'
            filename = f'splits_{i}.csv'
            args.splits_dir = os.path.join(splits_folder, filename)
            args.mode = 'test'
            _, acc, wf1, mf1, mi_auc, ma_auc, y_true, y_scores = train(data_folder, modelpath, args, i)
            y_true_list.append(y_true)
            y_scores_list.append(y_scores)
        from draw_roc import draw_roc
        draw_roc(y_true_list, y_scores_list,)
    else:
        for i in range(0, 5):
            print(f"Experiment based on splits {i+1} started")
            splits_folder = '/home/wangshijin/projects/DEQFusion/experiments/BRCA/splits/GC/'
            filename = f'splits_{i}.csv'
            args.splits_dir = os.path.join(splits_folder, filename)
            args.mode = 'train'
            _, acc, wf1, mf1, mi_auc, ma_auc, _, _ = train(data_folder, modelpath, args, i)
            accs.append(acc)
            wf1s.append(wf1)
            mf1s.append(mf1)
            mi_aucs.append(mi_auc)
            ma_aucs.append(ma_auc)
            print(acc, wf1, mf1, mi_auc, ma_auc)
            args.mode = 'test'
            trace, acc, wf1, mf1, mi_auc, ma_auc, y_true_list, y_scores_list = train(data_folder, modelpath, args, i)
    #         print(len(trace))
            traces.append(trace)
    #     np.save(f'trace_deq.npy', traces)
        np.save(f'trace_fuse_only.npy', traces)  # change this name accordingly for convergence plot
        print("Accuracy", accs)
        print("Weighted F1", wf1s)
        print("Macro F1", mf1s)
        print("Micro AUC", mi_aucs)
        print("Macro AUC", ma_aucs)
