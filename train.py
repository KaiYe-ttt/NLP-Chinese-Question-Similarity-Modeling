import torch
import torch.nn as nn
from model import BiLSTM_Attention
from loss import contrastive_loss
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import LCQMCDataset
from utils import build_vocab
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= EarlyStopping =================
class EarlyStopping:
    def __init__(self, patience=3):
        self.patience = patience
        self.best_acc = 0
        self.counter = 0

    def step(self, acc, model):
        if acc > self.best_acc:
            self.best_acc = acc
            self.counter = 0
            torch.save(model.state_dict(), "best_model.pt")
            print("✅ 保存最优模型！")
            return False
        else:
            self.counter += 1
            print(f"EarlyStopping计数: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                print("⛔ 提前停止训练")
                return True
            return False


# ================= 训练 =================
def train(model, train_loader, dev_loader, epochs=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ce_loss_fn = nn.CrossEntropyLoss()

    model.to(device)

    early_stopping = EarlyStopping(patience=3)

    train_losses = []
    dev_accs = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for s1, s2, label in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            s1, s2, label = s1.to(device), s2.to(device), label.to(device)

            logits, h1, h2 = model(s1, s2)

            ce_loss = ce_loss_fn(logits, label)
            con_loss = contrastive_loss(h1, h2, label.float())

            loss = ce_loss + 0.05 * con_loss  # 调小权重

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)

        print(f"Epoch {epoch+1} Loss: {avg_loss:.4f}")

        acc = evaluate(model, dev_loader)
        dev_accs.append(acc)

        # EarlyStopping
        if early_stopping.step(acc, model):
            break

    # 画图
    plot_curve(train_losses, dev_accs)


# ================= 验证 =================
def evaluate(model, data_loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for s1, s2, label in data_loader:
            s1, s2, label = s1.to(device), s2.to(device), label.to(device)

            logits, _, _ = model(s1, s2)
            pred = torch.argmax(logits, dim=1)

            correct += (pred == label).sum().item()
            total += label.size(0)

    acc = correct / total
    print(f"Dev Accuracy: {acc:.4f}")
    return acc


# ================= 画图 =================
def plot_curve(losses, accs):
    plt.figure()

    plt.subplot(2, 1, 1)
    plt.plot(losses)
    plt.title("Train Loss")

    plt.subplot(2, 1, 2)
    plt.plot(accs)
    plt.title("Dev Accuracy")

    plt.tight_layout()
    plt.savefig("training_curve.png")
    print("📊 已保存训练曲线：training_curve.png")

    plt.show()


# ================= 主函数 =================
if __name__ == "__main__":
    print("开始加载数据...")

    train_path = "data/train.tsv"
    val_path = "data/val.tsv"

    vocab = build_vocab(train_path)
    print("vocab size:", len(vocab))

    train_dataset = LCQMCDataset(train_path, vocab)
    val_dataset = LCQMCDataset(val_path, vocab)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    model = BiLSTM_Attention(vocab_size=len(vocab))

    train(model, train_loader, val_loader)