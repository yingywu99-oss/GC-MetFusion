import os
import random
import numpy as np
import pandas as pd

# 数据路径
data_path = r'/database2/clj/ct_hist_files/tumor_vs_normal_resnet_features/pt_CTransPath'
all_files = os.listdir(data_path)

def select_list(total, sub):
    ret = []
    for i in sub:
        tmp = [xx for xx in total if xx.startswith(i)]
        ret += tmp
    return ret

src_csv = r'/database2/clj/05-histology_ct_78.5/xiameng_xuexing.csv'
df = pd.read_csv(src_csv)
df_index = list(df['ct'])
save_dir = r'/database2/clj/05-histology_ct_78.5/xiameng_xuexing_splits'
os.makedirs(save_dir, exist_ok=True)

data_dir = data_path

idxs, labels = np.array(df['ct']), np.array(df['label'])

for i in range(5):
    # 分别为每个类别创建列表
    class_0 = idxs[labels == 0]
    class_1 = idxs[labels == 1]
   
    
    n0, n1= len(class_0), len(class_1)

    random.seed(i)
    random.shuffle(class_0)
    random.shuffle(class_1)
    

    train_class_0 = list(class_0[:int(0.8*n0)])
    train_class_1 = list(class_1[:int(0.8*n1)])
    
    
    test_class_0 = list(class_0[int(0.8*n0):])
    test_class_1 = list(class_1[int(0.8*n1):])
    
    
    train_split = {'train_set': train_class_0 + train_class_1 ,
                   'train_label': [0.]*len(train_class_0) + [1.]*len(train_class_1) }
    test_split = {'test_set': test_class_0 + test_class_1 ,
                  'test_label': [0.]*len(test_class_0) + [1.]*len(test_class_1) }
    
    df_train = pd.DataFrame(train_split)
    df_test = pd.DataFrame(test_split)
    df_cur = pd.concat([df_train, df_test], axis=1)
    df_cur.to_csv(os.path.join(save_dir, 'split_{:d}.csv'.format(i)))

print('Done')