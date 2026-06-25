'''from torch.utils.data import Dataset as _CIFARBase
from torchvision import datasets as tv_datasets
from torchvision import transforms as _cifar_transforms

class CIFAR10Dataset(_CIFARBase):
    def __init__(self, root, size, train=True, data_ratio=1.0, download=True):
        self.transform = _cifar_transforms.Compose([
            _cifar_transforms.Resize(size),
            _cifar_transforms.RandomHorizontalFlip(),
            _cifar_transforms.ToTensor(),
            _cifar_transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True),
        ])
        self.base = tv_datasets.CIFAR10(root=root, train=train, download=download)
        self.length = max(1, int(len(self.base) * float(data_ratio)))

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        img, _label = self.base[index % len(self.base)]
        return self.transform(img)'''










from io import BytesIO

import lmdb
from PIL import Image
from torch.utils.data import Dataset


class MultiResolutionDataset(Dataset):
    def __init__(self, path, transform, resolution=256):
        self.env = lmdb.open(
            path,
            max_readers=32,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

        if not self.env:
            raise IOError('Cannot open lmdb dataset', path)

        with self.env.begin(write=False) as txn:
            self.length = int(txn.get('length'.encode('utf-8')).decode('utf-8'))

        self.resolution = resolution
        self.transform = transform

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        with self.env.begin(write=False) as txn:
            key = f'{self.resolution}-{str(index).zfill(5)}'.encode('utf-8')
            img_bytes = txn.get(key)

        buffer = BytesIO(img_bytes)
        img = Image.open(buffer)
        img = self.transform(img)

        return img
