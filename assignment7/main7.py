"""
과제 7 - MNIST 다층 퍼셉트론 (PyTorch)
  기본 모델: 강의 코드와 같은 MLP (784 → 256 → 10), ReLU, Adam(lr = 1e-3), batch 128
  훈련 60,000개 중 6,000개를 검증 집합으로 분리 → 비교·선택은 검증 집합, 테스트 집합은 마지막에 한 번만
  비교 실험
    A: 은닉층 1개 vs 3개          B: ReLU vs 시그모이드 (은닉층 3개)
    C: 학습률 0.1 / 0.01 / 0.001   D: 훈련 vs 검증 곡선 (과잉적합 시작 epoch)
    E: 픽셀 순서를 고정된 무작위 순서로 섞은 MNIST → MLP vs CNN

실험마다 바꾸는 요소는 하나만 두고, 나머지(초기값 seed, 배치 순서, epoch)는 전부 같게 맞췄다.
그래야 결과 차이를 그 요소 탓이라고 말할 수 있음.
테스트 집합을 보면서 모델을 고르면 테스트 성능이 낙관적으로 부풀려지므로, 고르는 건 전부 검증 집합으로 함.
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
DATA_DIR = os.path.join(HERE, "data")            # MNIST는 처음 실행할 때 자동으로 내려받음 (저장소에는 안 올림)
OUT_DIR = os.path.join(HERE, "output_hw7")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 128                # 1 epoch = 54,000 / 128 ≈ 422 step
epochs = 10                     # 비교 실험 A, B, C
epochs_long = 30                # 실험 D (과잉적합 확인용) → 검증 손실이 다시 올라가는 지점이 보일 만큼 길게
SEED = 0


# ------------------------------------------------------------
# 데이터: 훈련 54,000 / 검증 6,000 / 테스트 10,000
# ------------------------------------------------------------
tfm = transforms.Compose([
    transforms.ToTensor(),                        # 0~255 → 0~1, (1, 28, 28)
    # MNIST 훈련 집합 전체의 평균·표준편차로 표준화 → 입력이 0 중심이 되어 초반 학습이 안정적
    transforms.Normalize((0.1307,), (0.3081,)),
])
full_train = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=tfm)
test_ds = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=tfm)
# seed를 고정해 분할해야 실험마다 같은 검증 집합으로 비교할 수 있음
train_ds, val_ds = random_split(full_train, [54000, 6000], generator=torch.Generator().manual_seed(SEED))

# 평가는 기울기가 필요 없어 메모리가 적게 들므로 배치를 크게 (섞을 필요도 없음)
val_dl = DataLoader(val_ds, batch_size=1000, shuffle=False)
test_dl = DataLoader(test_ds, batch_size=1000, shuffle=False)


# ------------------------------------------------------------
# 모델: 은닉층 수와 활성 함수를 바꿀 수 있는 MLP
# ------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, hidden=(256,), act="relu"):
        super().__init__()
        sizes = [28 * 28, *hidden]
        # ModuleList로 감싸야 model.parameters()에 등록돼서 옵티마이저가 갱신함 (그냥 리스트면 학습이 안 됨)
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.out = nn.Linear(sizes[-1], 10)
        self.act = F.relu if act == "relu" else torch.sigmoid

    def forward(self, x):
        x = x.view(x.size(0), -1)              # (B, 1, 28, 28) → (B, 784)  ← 이 순간 '어느 픽셀이 이웃인지' 정보가 사라짐
        for layer in self.hidden:
            # 활성 함수가 없으면 선형층을 몇 개 쌓아도 결국 선형 변환 하나와 같음 → 비선형성이 있어야 깊이가 의미 있음
            x = self.act(layer(x))
        return self.out(x)                     # 로짓 (softmax는 CrossEntropyLoss 안에서 계산)


class CNN(nn.Module):
    # 실험 E 비교용 작은 CNN: 3x3 합성곱 2번 + 풀링 → 완전연결
    # 합성곱은 3×3 이웃만 보고(지역성), 같은 필터를 모든 위치에 씀(가중치 공유) → 영상의 공간 구조를 전제로 한 모델
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)     # padding=1: 3×3이라 크기 유지 (28 → 28)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc = nn.Linear(64 * 7 * 7, 128)
        self.out = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)       # (B, 32, 14, 14)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)       # (B, 64, 7, 7)
        return self.out(F.relu(self.fc(x.flatten(1))))


class Shuffled(nn.Module):
    # 입력 영상의 픽셀 순서를 고정된 순서 perm으로 섞은 뒤 모델에 넣음 (모든 영상에 같은 순서)
    # 정보량은 그대로(되돌릴 수 있는 변환)이고 '이웃 관계'만 깨짐 → 각 모델이 공간 구조를 쓰는지 확인하는 실험
    # 모델 안에 넣어 두면 훈련·검증·시각화 어디서든 같은 순서가 자동으로 적용됨
    def __init__(self, model, perm):
        super().__init__()
        self.model, self.perm = model, perm

    def forward(self, x):
        b = x.size(0)
        return self.model(x.view(b, -1)[:, self.perm].view(b, 1, 28, 28))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()                                   # 평가 때는 계산 그래프를 안 만들어서 빠르고 메모리도 적게 씀
def evaluate(model, loader):
    model.eval()
    # reduction="sum"으로 더한 뒤 전체 개수로 나눠야 마지막 배치 크기가 달라도 정확한 평균이 됨
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss += criterion(logits, labels).item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return loss / total, correct / total * 100


def train(name, hidden=(256,), act="relu", lr=1e-3, n_epochs=epochs, make=None):
    torch.manual_seed(SEED)                    # 같은 초기값·같은 배치 순서로 공정하게 비교
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          generator=torch.Generator().manual_seed(SEED))
    model = (make() if make else MLP(hidden, act)).to(device)    # make: 다른 모델을 쓸 때 (실험 E)
    # Adam: 매개변수마다 기울기 크기의 이동평균으로 갱신 폭을 조절 → 기울기가 작은 층도 어느 정도 학습됨
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    # CrossEntropyLoss = log_softmax + NLL → 정답 클래스 확률 o_t에 대해 J = −log o_t
    criterion = nn.CrossEntropyLoss()
    log = {"name": name, "params": n_params(model), "step_loss": [], "step_acc": [], "grad1": [],
           "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_state, best_loss = None, float("inf")
    start = time.perf_counter()
    for epoch in range(1, n_epochs + 1):
        model.train()
        running_loss = correct = total = 0
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(device), labels.to(device)
            optim.zero_grad()                  # PyTorch는 기울기를 누적하므로 매 step 초기화
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()                    # 역전파: 연쇄 법칙으로 모든 가중치의 ∂J/∂w 계산
            # 실험 B: 시그모이드는 도함수가 최대 0.25라 층을 거칠 때마다 기울기가 줄어듦(기울기 소실)
            #   → 입력에서 가장 먼 첫 층의 기울기 크기를 기록해 ReLU와 직접 비교
            log["grad1"].append(next(model.parameters()).grad.abs().mean().item())   # 첫 층 기울기 크기
            optim.step()                       # 가중치 갱신 (배치 하나마다 한 번)

            preds = logits.argmax(dim=1)
            log["step_loss"].append(loss.item())
            log["step_acc"].append((preds == labels).float().mean().item() * 100)
            running_loss += loss.item() * imgs.size(0)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        # 훈련 손실은 epoch 동안 가중치가 바뀌는 중에 잰 평균이라, epoch 끝 기준인 검증 손실보다 약간 불리하게 나옴
        v_loss, v_acc = evaluate(model, val_dl)
        log["train_loss"].append(running_loss / total)
        log["train_acc"].append(correct / total * 100)
        log["val_loss"].append(v_loss)
        log["val_acc"].append(v_acc)
        if v_loss < best_loss:                 # 검증 손실이 가장 낮은 시점의 가중치 저장
            best_loss = v_loss
            # clone 안 하면 이후 학습으로 값이 계속 바뀌는 같은 텐서를 가리키게 됨
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  [{name}] epoch {epoch:2d}: train loss {running_loss / total:.4f} acc {correct / total * 100:.2f}% "
              f"| val loss {v_loss:.4f} acc {v_acc:.2f}%")
    log["time"] = time.perf_counter() - start
    log["best_state"] = best_state
    return model, log


# ------------------------------------------------------------
# 그래프
# ------------------------------------------------------------
def smooth(values, k=20):
    # step별 값은 배치마다 샘플이 달라 많이 흔들려서, 20 step 이동평균으로 추세를 봄
    t = torch.tensor(values)
    return torch.nn.functional.avg_pool1d(t[None, None], k, 1, padding=0)[0, 0].tolist() if len(values) > k else values


def plot_steps(log, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, ylabel in [(axes[0], "step_loss", "loss"), (axes[1], "step_acc", "accuracy (%)")]:
        ax.plot(log[key], color="lightgray", lw=0.6, label="each step")
        # 이동평균은 k−1개 짧아지므로 x축을 19부터 시작해 원래 step 위치에 맞춤
        ax.plot(range(19, 19 + len(smooth(log[key]))), smooth(log[key]), color="tab:blue", label="moving avg (20 steps)")
        ax.set_xlabel("step")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(80, 100)
    fig.suptitle(f"{log['name']}: step-wise training loss / accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_compare(logs, path, title, steps=False, loss_max=None, acc_min=None):
    # steps=True: 학습 초반 속도 차이(실험 B, C)를 보려고 step 단위 훈련 곡선
    # steps=False: 최종 일반화 성능(실험 A, E)을 보려고 epoch 단위 검증 곡선
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for log in logs:
        if steps:
            axes[0].plot(range(19, 19 + len(smooth(log["step_loss"]))), smooth(log["step_loss"]), label=log["name"])
            axes[1].plot(range(19, 19 + len(smooth(log["step_acc"]))), smooth(log["step_acc"]), label=log["name"])
        else:
            ep = range(1, len(log["val_loss"]) + 1)
            axes[0].plot(ep, log["val_loss"], "o-", ms=3, label=log["name"])
            axes[1].plot(ep, log["val_acc"], "o-", ms=3, label=log["name"])
    xlabel = "step" if steps else "epoch"
    axes[0].set_ylabel("train loss (20-step avg)" if steps else "validation loss")
    axes[1].set_ylabel("train accuracy (%)" if steps else "validation accuracy (%)")
    axes[0].set_ylim(0, loss_max or (1 if steps else 0.5))
    axes[1].set_ylim(acc_min if acc_min is not None else (80 if steps else 90), 100)
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_overfit(log, path):
    # 훈련 손실은 계속 줄어드는데 검증 손실이 다시 오르기 시작하는 지점 = 과잉적합 시작
    ep = range(1, len(log["val_loss"]) + 1)
    best = min(range(len(log["val_loss"])), key=lambda i: log["val_loss"][i]) + 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(ep, log["train_loss"], "o-", ms=3, label="train")
    axes[0].plot(ep, log["val_loss"], "o-", ms=3, label="validation")
    axes[1].plot(ep, log["train_acc"], "o-", ms=3, label="train")
    axes[1].plot(ep, log["val_acc"], "o-", ms=3, label="validation")
    for ax, ylabel in [(axes[0], "loss"), (axes[1], "accuracy (%)")]:
        ax.axvline(best, color="red", ls="--", lw=1, label=f"min val loss (epoch {best})")
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[1].set_ylim(95, 100.2)
    fig.suptitle("D: train vs validation (1 hidden layer, ReLU, lr 0.001)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return best


@torch.no_grad()
def show_samples(model, path_pred, path_wrong):
    model.eval()
    imgs, labels = next(iter(DataLoader(val_ds, batch_size=6000, shuffle=False)))   # 검증 집합 전체를 한 번에
    probs = F.softmax(model(imgs.to(device)), dim=1).cpu()
    conf, preds = probs.max(dim=1)                       # 확신도 = 가장 큰 softmax 확률
    raw = imgs * 0.3081 + 0.1307                          # 정규화 되돌려서 보기 좋게

    # 검증 집합 예측 샘플 10개
    fig, axes = plt.subplots(2, 5, figsize=(11, 5.6))
    for ax, i in zip(axes.ravel(), range(10)):
        ax.imshow(raw[i, 0], cmap="gray")
        ok = preds[i] == labels[i]
        ax.set_title(f"true {labels[i]} / pred {preds[i]}\n({conf[i] * 100:.1f}%)", fontsize=10,
                     color="green" if ok else "red")
        ax.axis("off")
    fig.suptitle("validation predictions (first 10)")
    fig.tight_layout()
    fig.savefig(path_pred, dpi=110)
    plt.close(fig)

    # 오분류 10개 (확신이 높았던 순)
    # 애매해서 틀린 것보다 '확신하면서 틀린 것'이 모델의 약점을 더 잘 보여줌
    wrong = (preds != labels).nonzero().flatten()
    wrong = wrong[conf[wrong].argsort(descending=True)][:10]
    fig, axes = plt.subplots(2, 5, figsize=(11, 5.6))
    print("\n[오분류 샘플]  (검증 집합 오분류 총 %d개)" % (preds != labels).sum().item())
    for ax, i in zip(axes.ravel(), wrong.tolist()):
        top2 = probs[i].topk(2)
        ax.imshow(raw[i, 0], cmap="gray")
        ax.set_title(f"true {labels[i]} / pred {preds[i]} ({conf[i] * 100:.0f}%)\n"
                     f"p(true) = {probs[i, labels[i]] * 100:.1f}%", fontsize=9, color="red")
        ax.axis("off")
        print(f"  index {i:4d}: 정답 {labels[i].item()} → 예측 {preds[i].item()} ({conf[i] * 100:.1f}%), "
              f"정답 확률 {probs[i, labels[i]] * 100:.1f}%")
    fig.suptitle("misclassified validation samples (most confident first)")
    fig.tight_layout()
    fig.savefig(path_wrong, dpi=110)
    plt.close(fig)


def show_shuffled(perm, path):
    # 원래 영상과 픽셀을 섞은 영상 비교 (사람 눈에는 섞은 영상이 잡음처럼 보임)
    imgs, labels = next(iter(DataLoader(val_ds, batch_size=5, shuffle=False)))
    raw = imgs * 0.3081 + 0.1307
    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    for i in range(5):
        axes[0, i].imshow(raw[i, 0], cmap="gray")
        axes[0, i].set_title(f"original ({labels[i]})", fontsize=9)
        axes[1, i].imshow(raw[i, 0].flatten()[perm].view(28, 28), cmap="gray")
        axes[1, i].set_title("shuffled", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"device: {device}, train {len(train_ds)} / val {len(val_ds)} / test {len(test_ds)}")

    # 기본 모델 (30 epoch, 실험 D 겸용) → 앞 10 epoch는 다른 실험의 기준으로 사용
    # seed가 같으면 30 epoch 학습의 앞 10 epoch는 10 epoch 학습과 똑같아서, 따로 한 번 더 돌릴 필요가 없음
    print("\n[기본 모델 / 실험 D] 1 hidden(256), ReLU, lr 0.001")
    base_model, base_long = train("1 hidden, ReLU, lr 0.001", n_epochs=epochs_long)
    base = {k: (v[:epochs] if k in ("train_loss", "train_acc", "val_loss", "val_acc") else v) for k, v in base_long.items()}
    steps_per_epoch = len(base_long["step_loss"]) // epochs_long
    for key in ("step_loss", "step_acc", "grad1"):
        base[key] = base_long[key][:steps_per_epoch * epochs]

    print("\n[실험 A, B] 은닉층 3개 (256-256-256)")
    _, deep_relu = train("3 hidden, ReLU", hidden=(256, 256, 256))
    _, deep_sig = train("3 hidden, sigmoid", hidden=(256, 256, 256), act="sigmoid")

    print("\n[실험 C] 학습률")
    _, lr01 = train("lr 0.1", lr=0.1)          # 너무 크면 최저점을 지나쳐 진동·발산
    _, lr001 = train("lr 0.01", lr=0.01)

    # 그래프
    plot_steps(base, os.path.join(OUT_DIR, "1_base_steps.png"))
    base["name"] = "1 hidden, ReLU"
    plot_compare([base, deep_relu], os.path.join(OUT_DIR, "2_A_depth.png"), "A: 1 vs 3 hidden layers (ReLU)")
    plot_compare([deep_relu, deep_sig], os.path.join(OUT_DIR, "3_B_activation.png"),
                 "B: ReLU vs sigmoid (3 hidden layers)", steps=True)
    base["name"] = "lr 0.001"
    plot_compare([lr01, lr001, base], os.path.join(OUT_DIR, "4_C_lr.png"), "C: learning rate (1 hidden, ReLU)",
                 steps=True, loss_max=2.5, acc_min=0)
    best_epoch = plot_overfit(base_long, os.path.join(OUT_DIR, "5_D_overfit.png"))

    # 표
    print("\n[결과 요약] (10 epoch 기준, 검증 집합)")
    print(f"{'실험':<22}{'매개변수 수':>12}{'1 epoch 검증 정확도':>18}{'최종 검증 정확도':>16}{'학습 시간':>10}")
    for name, log in [("1 hidden, ReLU", base), ("3 hidden, ReLU", deep_relu), ("3 hidden, sigmoid", deep_sig),
                      ("lr 0.1", lr01), ("lr 0.01", lr001)]:
        t = log["time"] * (epochs / epochs_long if log is base else 1)     # 기본 모델은 30 epoch 시간을 10 epoch 기준으로 환산
        print(f"{name:<22}{log['params']:>12,}{log['val_acc'][0]:>17.2f}%{log['val_acc'][-1]:>15.2f}%{t:>9.1f}s")
    print(f"\n첫 100 step 첫 층 평균 기울기 크기: ReLU {sum(deep_relu['grad1'][:100]) / 100:.2e}, "
          f"sigmoid {sum(deep_sig['grad1'][:100]) / 100:.2e}")
    print(f"[D] 검증 손실 최소 epoch: {best_epoch} (val loss {base_long['val_loss'][best_epoch - 1]:.4f}), "
          f"30 epoch 때 train acc {base_long['train_acc'][-1]:.2f}% / val acc {base_long['val_acc'][-1]:.2f}%")

    # 최종 모델: 기본 모델에서 검증 손실이 가장 낮았던 epoch의 가중치 (검증 집합으로 선택)
    # 검증 정확도는 비슷하게 유지돼도 검증 손실이 오르면 '틀린 샘플을 점점 더 확신'하는 중이라, 손실 기준으로 고름
    base_model.load_state_dict(base_long["best_state"])
    v_loss, v_acc = evaluate(base_model, val_dl)
    print(f"\n[최종 모델] epoch {best_epoch} 가중치, val acc {v_acc:.2f}%")
    show_samples(base_model, os.path.join(OUT_DIR, "6_val_predictions.png"), os.path.join(OUT_DIR, "7_misclassified.png"))

    # 실험 E: 픽셀 순서 섞기
    # 예상: MLP는 원래부터 픽셀 위치 관계를 안 쓰니 그대로, CNN은 3×3 이웃이 의미 없어져 성능이 떨어짐
    print("\n[실험 E] 픽셀 순서를 고정된 무작위 순서로 섞은 MNIST")
    perm = torch.randperm(28 * 28, generator=torch.Generator().manual_seed(SEED)).to(device)
    _, mlp_shuf = train("MLP, shuffled", make=lambda: Shuffled(MLP(), perm))
    _, cnn_orig = train("CNN, original", make=CNN)
    _, cnn_shuf = train("CNN, shuffled", make=lambda: Shuffled(CNN(), perm))
    base["name"] = "MLP, original"
    plot_compare([base, mlp_shuf, cnn_orig, cnn_shuf], os.path.join(OUT_DIR, "8_E_shuffle.png"),
                 "E: original vs pixel-shuffled MNIST", acc_min=90)
    show_shuffled(perm.cpu(), os.path.join(OUT_DIR, "9_E_shuffled_samples.png"))
    print(f"\n{'실험 E':<22}{'원래 순서':>10}{'섞은 순서':>10}  (10 epoch 검증 정확도)")
    print(f"{'MLP':<22}{base['val_acc'][-1]:>9.2f}%{mlp_shuf['val_acc'][-1]:>9.2f}%")
    print(f"{'CNN':<22}{cnn_orig['val_acc'][-1]:>9.2f}%{cnn_shuf['val_acc'][-1]:>9.2f}%")

    # 테스트 집합은 마지막에 한 번만
    # 여기서 나온 값을 보고 다시 모델을 고치면 테스트 집합이 검증 집합 역할을 하게 되니, 결과 보고용으로만 사용
    test_loss, test_acc = evaluate(base_model, test_dl)
    print(f"\n[테스트] 최종 모델 test acc {test_acc:.2f}% (loss {test_loss:.4f})")
