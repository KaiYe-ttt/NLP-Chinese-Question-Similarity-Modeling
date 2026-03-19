import torch
from torch.utils.data import Dataset

class LCQMCDataset(Dataset):
    def __init__(self, file_path, vocab, max_len=50):
        self.data = []
        self.vocab = vocab
        self.max_len = max_len

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                s1, s2, label = line.strip().split('\t')
                self.data.append((s1, s2, int(label)))

    def encode(self, text):
        ids = [self.vocab.get(c, 1) for c in text]  # 1 = UNK

        # padding / truncation
        if len(ids) < self.max_len:
            ids += [0] * (self.max_len - len(ids))
        else:
            ids = ids[:self.max_len]

        return torch.tensor(ids)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        s1, s2, label = self.data[idx]

        return self.encode(s1), self.encode(s2), torch.tensor(label)