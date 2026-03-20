import argparse
import os
import torch
from exp import Exp_SoftSensor


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SE-LLM for C5 Soft Sensor')

    # Basic config
    parser.add_argument('--is_training', type=int, default=1, help='training or testing')
    parser.add_argument('--model_id', type=str, default='C5_SoftSensor', help='model id')

    # Data config
    parser.add_argument('--root_path', type=str, default='../dataset/C5', help='root path of data')
    parser.add_argument('--data_path', type=str, default='C5.csv', help='data file')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='model checkpoints')

    # Model config
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='label length')
    parser.add_argument('--token_len', type=int, default=48, help='token length')
    parser.add_argument('--mlp_hidden_dim', type=int, default=256, help='MLP hidden dim')
    parser.add_argument('--mlp_hidden_layers', type=int, default=2, help='MLP hidden layers')
    parser.add_argument('--mlp_activation', type=str, default='tanh', help='MLP activation')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')

    # Training config
    parser.add_argument('--num_workers', type=int, default=0, help='data loader workers')
    parser.add_argument('--train_epochs', type=int, default=50, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='weight decay')
    parser.add_argument('--cosine', type=bool, default=True, help='use cosine lr scheduler')
    parser.add_argument('--tmax', type=int, default=10, help='cosine scheduler T_max')

    # GPU
    parser.add_argument('--gpu', type=int, default=0, help='gpu id')

    args = parser.parse_args()

    setting = f'{args.model_id}_sl{args.seq_len}_tl{args.token_len}_lr{args.learning_rate}_bs{args.batch_size}'

    exp = Exp_SoftSensor(args)

    if args.is_training:
        print(f'>>>>>>>start training: {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>>')
        exp.train(setting)
        print(f'>>>>>>>testing: {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        exp.test(setting)
    else:
        print(f'>>>>>>>testing: {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        exp.test(setting)
