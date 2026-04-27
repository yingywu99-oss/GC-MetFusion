import os
import numpy as np
import pandas as pd
from torch import nn
import torch
from torch.utils.data import dataset


import os
import numpy as np
import pandas as pd
from torch import nn
import torch
from torch.utils.data import dataset
import nibabel
from scipy import ndimage

class HistCT:
    def __init__(self, ct_root,hist_root, mask_root,csv_file, split, phase='train'):
        super(HistCT, self).__init__()
        self.ct_root = ct_root
        self.hist_root = hist_root
        self.mask_root = mask_root
        self.df = pd.read_csv(csv_file)
        self.df.index = list(self.df['ct'])
        self.split = pd.read_csv(split)

        if phase == 'train':
            self.ct = self.split['train_set']
            self.hist = self.df.loc[self.ct]['hist']
            self.labels = [i for i in self.split['train_label']]
            # self.transform = train_transform
        elif phase == 'test':
            self.ct = [i for i in self.split['test_set'] if not pd.isna(i)]
            self.hist = self.df.loc[self.ct]['hist']
            self.labels = [i for i in self.split['test_label'] if not pd.isna(i)]
            # self.transform = val_transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, item):
        ct = self.ct[item]
        mask = self.ct[item]
        hist = self.hist.iloc[item]
        all_hist = [i for i in os.listdir(self.hist_root) if i.split('.')[0] in hist.split('.')[0]]
        # if len(all_hist) == 0:
        #     print(1)
        img_name = os.path.join(os.path.join(self.ct_root, ct + '.nii.gz'))
        assert os.path.isfile(img_name)
        ct_img = nibabel.load(img_name)  
        assert ct_img is not None
        
        # ct_array = self.__training_data_process__(ct_img)
        ct_img = ct_img.get_fdata()
        ct_array = self.__resize_data__(ct_img)
        ct_array = self.apply_window(ct_array)
        ct_array = self.__nii2tensorarray__(ct_array) 
       
        mask_name = os.path.join(os.path.join(self.mask_root, ct + '.nii.gz'))
        mask_img = nibabel.load(mask_name)
        mask_array = mask_img.get_fdata()
        mask_array = self.__resize_data__(mask_array)
        mask_array = self.__nii2tensorarray__(mask_array)
        # ct_array = np.load(os.path.join(self.ct_root, ct + '.npy'))
        ct_array = torch.Tensor(ct_array).repeat( 3, 1, 1, 1)
        mask_array = torch.Tensor(mask_array).repeat( 3, 1, 1, 1)
        # ct_array = self._norm(ct_array)
        # mask_array = np.load(os.path.join(self.mask_root, mask + '.npy'))
        # mask_array = torch.Tensor(mask_array).unsqueeze(0).repeat(3, 1, 1, 1)
        # mask_array = self._norm(mask_array)
        hist_pt = torch.load(os.path.join(self.hist_root, all_hist[0]))
        label = self.labels[item]
        

        return ct_array, hist_pt, mask_array,label

    def _norm(self, data):
        x_max = data.max()
        x_min = data.min()
        data_norm = (data - x_min) / (x_max - x_min)
        return data_norm
    
    def __itensity_normalize_one_volume__(self, volume):
        """
        normalize the itensity of an nd volume based on the mean and std of nonzeor region
        inputs:
            volume: the input nd volume
        outputs:
            out: the normalized nd volume
        """
        
        pixels = volume[volume > 0]
        mean = pixels.mean()
        std  = pixels.std()
        out = (volume - mean)/std
        out_random = np.random.normal(0, 1, size = volume.shape)
        out[volume == 0] = out_random[volume == 0]
        return out

    def __resize_data__(self, data):
        """
        Resize the data to the input size
        """ 
        [depth, height, width] = data.shape
        scale = [512*1.0/depth, 512*1.0/height, width*1.0/width]  
        data = ndimage.interpolation.zoom(data, scale, order=0)

        return data


    def __training_data_process__(self, data): 

        data = data.get_fdata()
        data = self.__resize_data__(data)
        # label = label.get_data()
        

        # data, label = self.__drop_invalid_range__(data, label)
        
        # data, label = self.__crop_data__(data, label) 

        # data = self.__resize_data__(data)
        # label = self.__resize_data__(label)


        data = self.apply_window(data)
        data = self.__itensity_normalize_one_volume__(data)

        return data


    def __testing_data_process__(self, data): 
        data = data.get_data()
        data = self.__resize_data__(data)
        data = self.__itensity_normalize_one_volume__(data)

        return data
    
    def apply_window(self, image, window_center=50, window_width=350):

        window_low = window_center - window_width / 2
        window_high = window_center + window_width / 2
        windowed_image = np.clip(image, window_low, window_high)
        windowed_image = ((windowed_image - window_low) / (window_high - window_low)) * 255.0
        windowed_image = windowed_image.astype(np.uint8)

        return windowed_image
    

    def __nii2tensorarray__(self, data):
        [x,y,z] = data.shape
        new_data = np.reshape(data, [1, z, y, x])
        new_data = new_data.astype("float32")
            
        return new_data
    
class SNNClassifier(nn.Module):
    def __init__(self):
        super(SNNClassifier, self).__init__()
        # 输入层到第一个隐藏层
        self.fc1 = nn.Linear(2048, 512)
        # SELU激活函数
        self.selu1 = nn.SELU()
        # AlphaDropout
        self.dropout1 = nn.AlphaDropout(0.1)
        
        # 第一个隐藏层到第二个隐藏层
        self.fc2 = nn.Linear(512, 128)
        # SELU激活函数
        self.selu2 = nn.SELU()
        # AlphaDropout
        self.dropout2 = nn.AlphaDropout(0.1)
        
        # 第二个隐藏层到输出层
        self.fc3 = nn.Linear(128, 2)
    
    def forward(self, x):
        # 输入层到第一个隐藏层
        x = self.selu1(self.fc1(x))
        x = self.dropout1(x)
        
        # 第一个隐藏层到第二个隐藏层
        x = self.selu2(self.fc2(x))
        x = self.dropout2(x)
        
        # 第二个隐藏层到输出层
        x = self.fc3(x)
        
        return x

# root = './data'
# csv_file = './data.csv'
# split = './splits/split_0.csv'
#
# d_set = HistCT(root, csv_file, split, phase='test')
# for i in range(len(d_set)):
#     x = d_set[i]
#     print(i)
# ct_array, hist_pt, label = d_set[0]
#
# print('Done')

