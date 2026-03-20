import torch
import torch.nn as nn
from torch import optim
import os
import numpy as np
from sklearn.metrics import r2_score
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_provider.data_factory import data_provider
from utils.tools import EarlyStopping
from utils.metrics import metric


class Exp_SoftSensor:
    """Experiment class for SE-LLM based C5 soft sensor"""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(f'cuda:{args.gpu}')
        self.model = self._build_model()

    def _build_model(self):
        from models import SE_SoftSensor
        return SE_SoftSensor(self.args).to(self.device)

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        p_list = [p for p in self.model.parameters() if p.requires_grad]
        return optim.Adam(p_list, lr=self.args.learning_rate, weight_decay=self.args.weight_decay)

    def _select_criterion(self):
        return nn.HuberLoss(delta=1.0)

    def vali(self, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self.model(batch_x, batch_x_mark, None, batch_y_mark)  # (bs, 1)
                batch_y_target = batch_y[:, 0, -1:]  # (bs, 1) - C5 target

                loss = criterion(outputs, batch_y_target)
                total_loss.append(loss.item())

        self.model.train()
        return np.average(total_loss)

    def train(self, setting):
        train_data, train_loader = self._get_data('train')
        vali_data, vali_loader = self._get_data('val')

        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        optimizer = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.cosine:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.args.tmax, eta_min=1e-8)

        for epoch in range(self.args.train_epochs):
            self.model.train()
            train_loss = []

            for batch_x, batch_y, batch_x_mark, batch_y_mark in train_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_x, batch_x_mark, None, batch_y_mark)  # (bs, 1)

                batch_y_target = batch_y[:, 0, -1:]  # (bs, 1) - C5 target
                loss = criterion(outputs, batch_y_target)
                train_loss.append(loss.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_loader, criterion)

            print(f"Epoch {epoch+1}/{self.args.train_epochs} | Train Loss: {train_loss:.6f} | Val Loss: {vali_loss:.6f}")

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break

            if self.args.cosine:
                scheduler.step()

        self.model.load_state_dict(torch.load(path + '/checkpoint.pth'))
        return self.model

    def test(self, setting):
        test_data, test_loader = self._get_data('test')

        ckpt_path = os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(ckpt_path))

        preds, trues = [], []
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self.model(batch_x, batch_x_mark, None, batch_y_mark)  # (bs, 1)
                batch_y_target = batch_y[:, 0, -1:]  # (bs, 1)

                preds.append(outputs.detach().cpu().numpy())
                trues.append(batch_y_target.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0).reshape(-1, 1)
        trues = np.concatenate(trues, axis=0).reshape(-1, 1)

        # Inverse transform to original scale
        preds_orig = test_data.inverse_transform(preds)
        trues_orig = test_data.inverse_transform(trues)

        # Compute metrics
        mae, mse, rmse, mape, mspe = metric(preds_orig, trues_orig)
        r2 = r2_score(trues_orig, preds_orig)

        print('='*50)
        print('Test Results:')
        print(f'MSE:  {mse:.4f}')
        print(f'MAE:  {mae:.4f}')
        print(f'RMSE: {rmse:.4f}')
        print(f'MAPE: {mape:.4f}%')
        print(f'R²:   {r2:.4f}')
        print('='*50)

        # Save results
        folder_path = f'./results/{setting}/'
        os.makedirs(folder_path, exist_ok=True)
        with open(f'{folder_path}/metrics.txt', 'w') as f:
            f.write(f'MSE: {mse:.4f}\nMAE: {mae:.4f}\nRMSE: {rmse:.4f}\n')
            f.write(f'MAPE: {mape:.4f}%\nR2: {r2:.4f}\n')

        np.save(f'{folder_path}/preds.npy', preds_orig)
        np.save(f'{folder_path}/trues.npy', trues_orig)
        print(f'Results saved to: {folder_path}')
