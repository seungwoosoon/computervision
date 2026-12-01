"""
과제 8 - MNIST로 MLP와 여러 CNN 비교 (PyTorch)
  모델: MLP, 작은 CNN(강의 p.78), LeNet-5, VGG 스타일, VGG + BN·드롭아웃
  모든 모델을 같은 조건으로 학습 (epoch 10, batch 128, Adam lr 0.001, seed 0)
  훈련 54,000 / 검증 6,000 (가중치 선택) / 테스트 10,000 (최종 평가에만)
  분석: 매개변수 수, 학습 곡선, 테스트 정확도, 이동한 테스트 영상의 정확도,
        첫 합성곱층 필터·특징 맵, 오분류 영상

CNN이 MLP보다 나은 이유를 '정확도 숫자' 말고 직접 확인할 수 있는 실험으로 보이고 싶었다.
  가중치 공유 → 매개변수가 적은데도 정확도가 높은가 (매개변수 수 비교)
  가중치 공유 + 풀링 → 숫자가 몇 픽셀 옮겨가도 맞히는가 (이동 실험)
  필터가 실제로 무엇을 배웠는가 (필터·특징 맵 시각화)
"""
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")            # MNIST는 처음 실행할 때 자동으로 내려받음
OUT_DIR = os.path.join(HERE, "output_hw8")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 128
epochs = 10
lr = 1e-3
SEED = 0
SHIFTS = [0, 1, 2, 3, 4]                     # 테스트 영상 이동 거리 (픽셀)
MEAN, STD = 0.1307, 0.3081
BG = (0 - MEAN) / STD                        # 정규화 후 배경(검은색) 값 → 이동으로 생긴 빈 곳을 0이 아니라 이 값으로 채워야 진짜 배경과 같음


# ------------------------------------------------------------
# 데이터
# ------------------------------------------------------------
tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
full_train = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=tfm)
test_ds = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=tfm)
train_ds, val_ds = random_split(full_train, [54000, 6000], generator=torch.Generator().manual_seed(SEED))   # 과제 7과 같은 분할
val_dl = DataLoader(val_ds, batch_size=1000, shuffle=False)
test_dl = DataLoader(test_ds, batch_size=1000, shuffle=False)


# ------------------------------------------------------------
# 모델
# ------------------------------------------------------------
class MLP(nn.Module):                        # 지난 과제의 기본 모델: 784 → 256 → 10
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 256)       # 입력 픽셀 위치마다 가중치가 따로 → 같은 획도 위치가 다르면 다른 입력
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


class CNN(nn.Module):                        # 강의 p.78의 작은 CNN
    def __init__(self):
        super().__init__()
        # 매개변수 수: conv1 (3·3·1+1)·32 = 320, conv2 (3·3·32+1)·64 = 18,496, fc 3136·10+10 = 31,370 → 50,186
        # MLP(203,530)의 1/4인데, 필터 하나를 영상 전체에 돌려 쓰기 때문(가중치 공유)
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)              # 2×2 중 최대값 → 크기 절반, 1픽셀 정도의 위치 변화는 흡수
        self.fc = nn.Linear(64 * 7 * 7, 10)

    def forward(self, x):                    # (B, 1, 28, 28)
        x = self.pool(F.relu(self.conv1(x)))     # (B, 32, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))     # (B, 64, 7, 7)   ← 두 번째 층의 3×3은 원본 기준 8×8 정도를 봄 (수용 영역이 커짐)
        return self.fc(x.flatten(1))             # (B, 10)


class LeNet5(nn.Module):                     # C-P-C-P-C-FC-FC (강의 p.21~22), 활성 함수는 ReLU, 최대 풀링
    # 원래 LeNet-5는 tanh·평균 풀링이지만, 다른 모델과 조건을 맞추려고 ReLU·최대 풀링으로 바꿈
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)     # 28x28에 패딩 2 → 원래 입력 32x32와 같은 효과
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 120, 5)             # 5×5 입력에 5×5 필터 → 출력 1×1, 사실상 완전연결층
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))     # (B, 6, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))     # (B, 16, 5, 5)   (14 − 5 + 1 = 10 → 풀링 5)
        x = F.relu(self.conv3(x)).flatten(1)     # (B, 120)
        return self.fc2(F.relu(self.fc1(x)))


class VGG(nn.Module):                        # 3x3 합성곱 2개씩 쌓고 풀링 (2블록) → FC 128 → 10
    # VGG 아이디어: 3×3 두 번 = 5×5 한 번과 같은 범위를 보면서, 매개변수는 적고(18 vs 25) 비선형성은 한 번 더 들어감
    def __init__(self, bn=False, dropout=0.0):
        super().__init__()

        def block(c_in, c_out):
            layers = []
            for c in (c_in, c_out):
                layers.append(nn.Conv2d(c, c_out, 3, padding=1))
                if bn:
                    # 배치마다 채널별 평균 0·분산 1로 맞춘 뒤 학습되는 γ, β로 다시 조절
                    # 앞 층이 바뀌어도 다음 층 입력의 범위가 크게 흔들리지 않아 학습이 안정적이고 약간의 규제 효과도 있음
                    layers.append(nn.BatchNorm2d(c_out))     # Conv → BN → ReLU
                layers.append(nn.ReLU())
            return nn.Sequential(*layers, nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 16), block(16, 32))   # (B, 32, 7, 7)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)    # 매개변수 대부분(약 20만 개)이 여기 → 과잉적합이 생기기 쉬운 곳이라 드롭아웃을 여기에 둠
        # 훈련 때 노드를 무작위로 p 비율만큼 끄고 나머지를 1/(1−p)배 → 특정 노드 몇 개에 기대어 외우지 못하게 함
        self.drop = nn.Dropout(dropout)          # 훈련 때만 동작, model.eval()이면 꺼짐
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.fc2(self.drop(F.relu(self.fc1(x))))


MODELS = [                                   # (이름, 모델 생성 함수)
    ("MLP", MLP),
    ("CNN", CNN),
    ("LeNet-5", LeNet5),
    ("VGG", VGG),
    ("VGG + BN + Dropout", lambda: VGG(bn=True, dropout=0.5)),   # VGG와 구조가 같아서 BN·드롭아웃 효과만 따로 볼 수 있음
]


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------
# 학습 / 평가
# ------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, shift=None):
    model.eval()                             # BN은 저장된 평균·분산을 쓰고, 드롭아웃은 꺼짐 → 꼭 eval()로 바꿔야 결과가 일정함
    loss = correct = total = 0
    for imgs, labels in loader:
        if shift is not None:
            imgs = shift_images(imgs, *shift)
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss / total, correct / total * 100


def train(name, make):
    torch.manual_seed(SEED)                  # 모든 모델을 같은 조건(초기값 seed, 배치 순서)으로
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    model = make().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    log = {"name": name, "params": n_params(model), "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_loss, best_state = float("inf"), None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()                        # 드롭아웃·BN을 훈련 모드로
        run_loss = correct = total = 0
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(device), labels.to(device)
            optim.zero_grad()
            logits = model(imgs)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optim.step()
            run_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        v_loss, v_acc = evaluate(model, val_dl)
        log["train_loss"].append(run_loss / total)
        log["train_acc"].append(correct / total * 100)     # 드롭아웃이 켜진 상태에서 잰 값이라 VGG+BN+Dropout은 훈련 정확도가 낮게 나옴
        log["val_loss"].append(v_loss)
        log["val_acc"].append(v_acc)
        if v_loss < best_loss:               # 검증 손실이 가장 낮은 epoch의 가중치 사용 (조기 종료)
            best_loss, log["best_epoch"] = v_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  [{name}] epoch {epoch:2d}: train loss {run_loss / total:.4f} acc {correct / total * 100:.2f}% "
              f"| val loss {v_loss:.4f} acc {v_acc:.2f}%")
    log["time"] = time.perf_counter() - start
    model.load_state_dict(best_state)
    return model, log


def shift_images(imgs, dx, dy):
    # 영상을 오른쪽으로 dx, 아래로 dy 픽셀 이동 (빈 곳은 배경색)
    # torch.roll은 반대편으로 넘어간 픽셀이 다시 들어와서, 배경으로 채운 새 텐서에 잘라 붙이는 방식으로 구현
    out = torch.full_like(imgs, BG)
    h, w = imgs.shape[-2:]
    out[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        imgs[..., max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def shift_accuracy(model, k):
    # 상하좌우 네 방향으로 k픽셀 이동한 테스트 정확도의 평균
    # 학습 때는 이동한 영상을 전혀 안 보여줬으므로, 구조 자체가 위치 변화에 얼마나 강한지를 보는 실험
    # MNIST 숫자는 20×20 박스를 28×28 가운데에 둔 것이라 4픽셀 정도까지는 숫자가 잘리지 않음
    if k == 0:
        return evaluate(model, test_dl)[1]
    return sum(evaluate(model, test_dl, s)[1] for s in [(k, 0), (-k, 0), (0, k), (0, -k)]) / 4


# ------------------------------------------------------------
# 그림
# ------------------------------------------------------------
def plot_curves(logs, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    ep = range(1, epochs + 1)
    for log in logs:
        axes[0, 0].plot(ep, log["train_loss"], "o-", ms=3, label=log["name"])
        axes[0, 1].plot(ep, log["val_loss"], "o-", ms=3, label=log["name"])
        axes[1, 0].plot(ep, log["train_acc"], "o-", ms=3, label=log["name"])
        axes[1, 1].plot(ep, log["val_acc"], "o-", ms=3, label=log["name"])
    for ax, title in zip(axes.ravel(), ["train loss", "validation loss", "train accuracy (%)", "validation accuracy (%)"]):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    # 모델 간 차이가 1%p 안쪽이라 y축을 좁혀야 구분됨
    axes[0, 0].set_ylim(0, 0.35)
    axes[0, 1].set_ylim(0, 0.15)
    axes[1, 0].set_ylim(88, 100.2)
    axes[1, 1].set_ylim(95.5, 100)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_shift(results, path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, accs in results.items():
        ax.plot(SHIFTS, accs, "o-", label=name)
    ax.set_xlabel("shift (pixels, average of up/down/left/right)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_xticks(SHIFTS)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def show_shift_examples(path):
    img = test_ds[0][0]
    fig, axes = plt.subplots(1, len(SHIFTS), figsize=(2 * len(SHIFTS), 2.3))
    for ax, k in zip(axes, SHIFTS):
        ax.imshow(shift_images(img, k, 0)[0] * STD + MEAN, cmap="gray")
        ax.axvline(13.5, color="red", lw=0.8)              # 영상 가운데 기준선
        ax.set_title(f"right {k}px")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


@torch.no_grad()
def show_filters(model, path_filter, path_map):
    # 첫 번째 합성곱층의 필터 32개 (3x3)와, 테스트 영상 한 장의 특징 맵 32장 (ReLU 후)
    # 학습이 잘 됐다면 필터가 무작위 잡음이 아니라 Sobel 같은 방향별 경계 검출기 모양이 나와야 함
    w = model.conv1.weight.cpu()[:, 0]                       # (32, 3, 3)
    fig, axes = plt.subplots(4, 8, figsize=(8, 4.4))
    for i, ax in enumerate(axes.ravel()):
        # 0을 흰색에 맞추려고 vmin/vmax를 ±최대 절댓값으로 대칭 → 빨강/파랑이 곧 양수/음수
        ax.imshow(w[i], cmap="bwr", vmin=-w.abs().max(), vmax=w.abs().max())
        ax.set_title(str(i), fontsize=8)
        ax.axis("off")
    fig.suptitle("conv1 filters (red: +, blue: -)")
    fig.tight_layout()
    fig.savefig(path_filter, dpi=110)
    plt.close(fig)

    img, label = test_ds[0]
    # 특징 맵 = 필터를 영상 전체에 돌린 결과 → 각 필터가 '어느 방향의 획'에 반응하는지 위치별로 보임
    maps = F.relu(model.conv1(img[None].to(device)))[0].cpu()   # (32, 28, 28)
    fig, axes = plt.subplots(4, 9, figsize=(11, 5.4))
    axes[0, 0].imshow(img[0] * STD + MEAN, cmap="gray")
    axes[0, 0].set_title(f"input ({label})", fontsize=8)
    for ax in axes[1:, 0]:
        ax.set_visible(False)
    for i in range(32):
        ax = axes[i // 8, i % 8 + 1]
        ax.imshow(maps[i], cmap="gray")
        ax.set_title(str(i), fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("conv1 feature maps after ReLU")
    fig.tight_layout()
    fig.savefig(path_map, dpi=110)
    plt.close(fig)


@torch.no_grad()
def show_wrong(models, path):
    # 가장 좋은 CNN이 틀린 테스트 영상 중 확신이 높은 10개 + 같은 영상에 대한 MLP의 예측
    # MLP도 같은 숫자로 틀렸다면 모델 문제라기보다 글씨 자체가 애매하다는 근거가 됨
    (name, model), (_, mlp) = models
    model.eval()
    mlp.eval()
    imgs, labels = next(iter(DataLoader(test_ds, batch_size=10000, shuffle=False)))
    probs = F.softmax(model(imgs.to(device)), 1).cpu()
    mlp_pred = mlp(imgs.to(device)).argmax(1).cpu()
    conf, preds = probs.max(1)
    wrong = (preds != labels).nonzero().flatten()
    wrong = wrong[conf[wrong].argsort(descending=True)][:10]
    print(f"\n[오분류] {name}: 테스트 {len(labels)}장 중 {(preds != labels).sum().item()}개, "
          f"MLP: {(mlp_pred != labels).sum().item()}개, 둘 다 틀림: {((preds != labels) & (mlp_pred != labels)).sum().item()}개")
    fig, axes = plt.subplots(2, 5, figsize=(11, 5.6))
    for ax, i in zip(axes.ravel(), wrong.tolist()):
        ax.imshow(imgs[i, 0] * STD + MEAN, cmap="gray")
        ax.set_title(f"true {labels[i]} / pred {preds[i]} ({conf[i] * 100:.0f}%)\nMLP pred {mlp_pred[i]}", fontsize=9, color="red")
        ax.axis("off")
        print(f"  index {i:4d}: 정답 {labels[i].item()} → {name} {preds[i].item()} ({conf[i] * 100:.1f}%), MLP {mlp_pred[i].item()}")
    fig.suptitle(f"misclassified test samples of {name} (most confident first)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"device: {device}, train {len(train_ds)} / val {len(val_ds)} / test {len(test_ds)}")

    trained, logs = {}, []
    for name, make in MODELS:
        print(f"\n[{name}]")
        model, log = train(name, make)
        trained[name] = model
        logs.append(log)
    plot_curves(logs, os.path.join(OUT_DIR, "1_curves.png"))

    # 테스트 집합: 학습과 가중치 선택이 끝난 뒤 각 모델을 한 번씩 평가 (원본 + 이동 영상)
    shift_res = {name: [shift_accuracy(m, k) for k in SHIFTS] for name, m in trained.items()}
    print(f"\n{'모델':<22}{'매개변수 수':>12}{'선택 epoch':>10}{'검증 정확도':>12}{'테스트 정확도':>13}{'학습 시간':>10}")
    for log in logs:
        v_acc = log["val_acc"][log["best_epoch"] - 1]
        print(f"{log['name']:<22}{log['params']:>12,}{log['best_epoch']:>10}{v_acc:>11.2f}%"
              f"{shift_res[log['name']][0]:>12.2f}%{log['time']:>9.0f}s")
    print("\n[이동한 테스트 영상의 정확도] (상하좌우 평균)")
    print(f"{'모델':<22}" + "".join(f"{k:>7}px" for k in SHIFTS))
    for name, accs in shift_res.items():
        print(f"{name:<22}" + "".join(f"{a:>8.2f}%" for a in accs))
    plot_shift(shift_res, os.path.join(OUT_DIR, "2_shift.png"))
    show_shift_examples(os.path.join(OUT_DIR, "3_shift_examples.png"))

    # 필터 시각화는 첫 층이 32개 3×3이라 한눈에 보기 좋은 작은 CNN으로
    show_filters(trained["CNN"], os.path.join(OUT_DIR, "4_conv1_filters.png"), os.path.join(OUT_DIR, "5_conv1_maps.png"))
    # 최고 모델도 테스트가 아니라 검증 정확도로 고름 (테스트로 고르면 테스트 결과가 부풀려짐)
    best = max(logs[1:], key=lambda g: g["val_acc"][g["best_epoch"] - 1])["name"]     # 검증 정확도가 가장 높은 CNN
    show_wrong([(best, trained[best]), ("MLP", trained["MLP"])], os.path.join(OUT_DIR, "6_misclassified.png"))
