from .data_loader import Dataset_C5_SoftSensor
from torch.utils.data import DataLoader


def data_provider(args, flag):
    """Create dataset and dataloader for C5 soft sensor task"""

    if flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
    elif flag == 'val':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size

    data_set = Dataset_C5_SoftSensor(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.token_len],
        scale=True
    )

    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last
    )

    print(f'{flag}: {len(data_set)} samples')
    return data_set, data_loader
