import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


class Dataset_C5_SoftSensor(Dataset):
    """
    C5 Soft Sensor Dataset
    - Training: Uses 43 process parameters + target variable
    - Testing: Only uses 43 process parameters to predict target
    """
    def __init__(self, root_path, flag='train', size=None, data_path='C5.csv', scale=True):
        self.seq_len = size[0]  # lookback window
        self.label_len = size[1]  # for compatibility
        self.token_len = size[2]  # token length for SE-LLM
        self.flag = flag

        assert flag in ['train', 'test', 'val']
        self.set_type = {'train': 0, 'val': 1, 'test': 2}[flag]

        self.scale = scale
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        # Split: 70% train, 15% val, 15% test
        num_train = int(len(df_raw) * 0.7)
        num_val = int(len(df_raw) * 0.15)

        border1s = [0, num_train, num_train + num_val]
        border2s = [num_train, num_train + num_val, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        # Columns: date(0) + 43 process vars(1-43) + target C5(44)
        df_x = df_raw.iloc[:, 1:44]  # 43 process parameters
        df_y = df_raw.iloc[:, 44:45]  # C5 target

        if self.scale:
            self.scaler_x = StandardScaler()
            self.scaler_y = StandardScaler()
            self.scaler_x.fit(df_x.iloc[border1s[0]:border2s[0]].values)
            self.scaler_y.fit(df_y.iloc[border1s[0]:border2s[0]].values)
            data_x = self.scaler_x.transform(df_x.values)
            data_y = self.scaler_y.transform(df_y.values)
        else:
            data_x = df_x.values
            data_y = df_y.values

        self.data_x = data_x[border1:border2]
        self.data_y = data_y[border1:border2]

        # Generate dummy timestamps
        self.data_stamp = torch.zeros((len(self.data_x), 1))

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len

        # Input: seq_len of process parameters
        seq_x = self.data_x[s_begin:s_end]  # (seq_len, 43)

        # Target: current value of C5 (for training) or future value
        seq_y = self.data_y[s_end:s_end+1]  # (1, 1)

        # Expand target to match model output shape
        seq_y = np.tile(seq_y, (1, 44))  # (1, 44) - replicate to match 43+1 dims

        # Time marks (dummy for compatibility)
        seq_x_mark = self.data_stamp[s_begin:s_end:self.token_len]
        seq_y_mark = torch.zeros((1, 1))

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len

    def inverse_transform(self, data):
        return self.scaler_y.inverse_transform(data)
