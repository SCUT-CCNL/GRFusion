import numpy as np
import pandas as pd
from utils import getAggHazardCV, calcGradMetrics, CI_pm

# models = ['omic', 'graph', 'path',
#           'pathomic', 'graphomic', 'pathgraphomic_B']
# model_names = ['Genomic SNN', 'Histology GCN', 'Histology CNN', 'Pathomic F. (CNN+SNN)', 'Pathomic F. (GCN+SNN)', 'Pathomic F. (CNN+GCN+SNN)']

models = [ "pathomic_vgg_snn10673_cat_surv", "pathomic_resnet_snn10673_cat_surv", "pathomic_resnet_sgcn_cat_surv", "pathomic_vgg_snn10673_surv_2", "pathomic_vgg_sgcn_surv_2", "pathomic_resnet_snn10673_surv_2", "pathomic_resnet_sgcn_surv_2"]
model_names = ["vgg+10673",  "resnet+10673", "resnet+sgcn", "vgg+10673", "vgg+sgcn", "resnet+10673", "resnet+sgcn"]


ckpt_name = './checkpoints/TCGA_GBMLGG/my_surv_grade/Good/MS'
cv_surv = [np.array(getAggHazardCV(ckpt_name=ckpt_name, model=model)) for model in models]
cv_surv = pd.DataFrame(np.array(cv_surv))
cv_surv.columns = ['Split %s' % str(k) for k in range(1,16)]
cv_surv.index = model_names
cv_surv['C-Index'] = [CI_pm(cv_surv.loc[model]) for model in model_names]
print(cv_surv[['C-Index']])

# ckpt_name = './checkpoints/TCGA_GBMLGG/my_surv_grade/Good/MS'
# cv_grad = [calcGradMetrics(ckpt_name=ckpt_name, model=model, avg='micro') for model in models]
# cv_grad = pd.DataFrame(np.stack(cv_grad))
# cv_grad.columns = ['AUC', 'Avg Precision', 'F1-Score', 'F1-Score (Grade IV)']
# cv_grad.index = model_names
# print(cv_grad)