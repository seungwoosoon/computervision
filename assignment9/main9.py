"""
과제 9 - CNN vs ViT, 데이터 양에 따른 비교 (CIFAR-10, timm)
  모델: ResNet-18 vs ViT-Tiny (패치 4x4, 32x32 입력 → 토큰 64개 + [CLS])
  학습 데이터: 10% / 50% / 100%      학습 방식: ① 처음부터  ② ImageNet-1k 사전학습 가중치에서 미세 조정
  추가: ViT 패치 크기 2 / 4 / 8 (100% 데이터)
  모든 실행은 같은 epoch, 같은 증강(랜덤 크롭 + 좌우 뒤집기), 같은 batch
  훈련 45,000 / 검증 5,000 (가중치 선택) / 테스트 10,000 (최종 평가에만)
  실행 결과는 results.json에 저장되어, 중간에 멈춰도 다시 실행하면 끝난 실험은 건너뜀
"""
import os
import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import datasets
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = "./data"
OUT_DIR = "./output_hw9"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 20
BATCH = 128
FRACS = [0.1, 0.5, 1.0]                      # 학습 데이터 비율
PATCHES = [2, 4, 8]                          # ViT 패치 크기 (100% 데이터에서 비교)
LR = {"scratch": 1e-3, "pretrained": 1e-4}   # 미세 조정은 이미 배운 가중치를 조금만 바꾸도록 작은 학습률
WEIGHT_DECAY = 0.05
WARMUP_EPOCHS = 1
SEED = 0
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)   # ImageNet 평균·표준편차 (사전학습 때와 같은 전처리)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
use_amp = device.type == "cuda"              # GPU에서는 16비트 혼합 정밀도로 빠르게


# ------------------------------------------------------------
# 데이터: 전체를 GPU에 올려 두고 증강도 GPU에서
# ------------------------------------------------------------
def load_cifar():
    train = datasets.CIFAR10(DATA_DIR, train=True, download=True)
    test = datasets.CIFAR10(DATA_DIR, train=False, download=True)
    to_t = lambda d: (torch.tensor(d.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(d.targets))
    x, y = to_t(train)
    x_te, y_te = to_t(test)
    # 클래스마다 500장씩 검증 집합으로 분리, 나머지 45,000장을 섞어 둠
    g = torch.Generator().manual_seed(SEED)
    val_idx, tr_idx = [], []
    for c in range(10):
        idx = (y == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        val_idx.append(idx[:500])
        tr_idx.append(idx[500:])
    data = {"val": (x[torch.cat(val_idx)], y[torch.cat(val_idx)]), "test": (x_te, y_te)}
    for f in FRACS:
        # 클래스마다 같은 비율만큼 앞에서부터 사용 → 10% ⊂ 50% ⊂ 100%, 클래스 비율 유지
        sub = torch.cat([idx[:round(len(idx) * f)] for idx in tr_idx])
        data[f] = (x[sub], y[sub])
    return {k: (a.to(device), b.to(device)) for k, (a, b) in data.items()}


def normalize(xb):
    return (xb.float() / 255 - MEAN.to(xb.device)) / STD.to(xb.device)


def augment(xb, g):
    # 랜덤 크롭 (4픽셀 0 패딩 후 32x32 자르기) + 좌우 뒤집기
    b = xb.size(0)
    pad = F.pad(xb, (4, 4, 4, 4))
    i = torch.randint(0, 9, (b,), generator=g).to(xb.device)
    j = torch.randint(0, 9, (b,), generator=g).to(xb.device)
    r = torch.arange(32, device=xb.device)
    rows = (i[:, None] + r)[:, None, :, None]
    cols = (j[:, None] + r)[:, None, None, :]
    out = pad[torch.arange(b, device=xb.device)[:, None, None, None], torch.arange(3, device=xb.device)[None, :, None, None], rows, cols]
    flip = (torch.rand(b, generator=g) < 0.5).to(xb.device)
    return torch.where(flip[:, None, None, None], out.flip(3), out)


# ------------------------------------------------------------
# 모델
# ------------------------------------------------------------
def make_model(arch, mode, patch=4):
    pretrained = mode == "pretrained"
    if arch == "ResNet-18":
        m = timm.create_model("resnet18", pretrained=pretrained, num_classes=10)
        # 32x32 입력에 맞게: 첫 합성곱 보폭 2 → 1, 최대 풀링 제거 (가중치 모양은 그대로라 사전학습 가중치 사용 가능)
        m.conv1.stride = (1, 1)
        m.maxpool = nn.Identity()
    else:
        # ViT-Tiny (D = 192, 12층, 헤드 3개). 사전학습 가중치는 ImageNet-1k로 학습한 DeiT-Tiny
        # 16x16 패치 → patch x patch로, 위치 임베딩 14x14 → (32/patch)^2 로 timm이 보간해서 불러옴
        m = timm.create_model("deit_tiny_patch16_224", pretrained=pretrained, num_classes=10, img_size=32, patch_size=patch)
    return m.to(device)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------
# 학습 / 평가
# ------------------------------------------------------------
@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    correct = 0
    for k in range(0, len(x), 500):
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            correct += (model(normalize(x[k:k + 500])).argmax(1) == y[k:k + 500]).sum().item()
    return correct / len(x) * 100


def train(data, arch, mode, frac, patch=4):
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    model = make_model(arch, mode, patch)
    x, y = data[frac]
    steps_per_epoch = (len(x) + BATCH - 1) // BATCH
    total, warmup = EPOCHS * steps_per_epoch, WARMUP_EPOCHS * steps_per_epoch
    optim = torch.optim.AdamW(model.parameters(), lr=LR[mode], weight_decay=WEIGHT_DECAY)
    # 학습률: 처음 1 epoch 동안 0 → LR로 올린 뒤 코사인으로 0까지 감소
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total - warmup, 1))))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    log = {"arch": arch, "mode": mode, "frac": frac, "patch": patch, "params": n_params(model),
           "train_loss": [], "train_acc": [], "val_acc": []}
    best_acc, best_state = -1, None
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(x), generator=g).to(device)
        run_loss = correct = 0
        for k in range(0, len(x), BATCH):
            idx = perm[k:k + BATCH]
            xb, yb = normalize(augment(x[idx], g)), y[idx]
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
        v_acc = evaluate(model, *data["val"])
        log["train_loss"].append(run_loss / len(x))
        log["train_acc"].append(correct / len(x) * 100)
        log["val_acc"].append(v_acc)
        if v_acc > best_acc:                     # 검증 정확도가 가장 높은 epoch의 가중치 사용
            best_acc, log["best_epoch"] = v_acc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"    epoch {epoch:2d}: train loss {run_loss / len(x):.4f} acc {correct / len(x) * 100:.2f}% | val acc {v_acc:.2f}%")
    log["time"] = time.perf_counter() - start
    model.load_state_dict(best_state)
    log["val_best"] = best_acc
    log["test_acc"] = evaluate(model, *data["test"])   # 테스트는 가중치 선택이 끝난 뒤 한 번만
    return model, log


# ------------------------------------------------------------
# 어텐션 맵 / Attention Rollout
# ------------------------------------------------------------
@torch.no_grad()
def get_attentions(model, xb):
    # 각 층의 주목 행렬 softmax(QK^T / √d) 를 꺼냄 → 층마다 (B, 헤드, 토큰, 토큰)
    attns = []

    def hook(module, inputs, output):
        t = inputs[0]
        b, n, c = t.shape
        qkv = module.qkv(t).reshape(b, n, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
        q, k = module.q_norm(qkv[0]), module.k_norm(qkv[1])
        attns.append(((q * module.scale) @ k.transpose(-2, -1)).softmax(-1).float())

    handles = [blk.attn.register_forward_hook(hook) for blk in model.blocks]
    model.eval()
    model(normalize(xb))
    for h in handles:
        h.remove()
    return attns


def attention_maps(model, xb):
    attns = get_attentions(model, xb)
    grid = int((attns[0].shape[-1] - 1) ** 0.5)
    last = attns[-1].mean(1)[:, 0, 1:]                       # 마지막 층, 헤드 평균, [CLS] → 패치
    eye = torch.eye(attns[0].shape[-1], device=xb.device)
    rollout = eye.expand(len(xb), -1, -1)
    for a in attns:                                          # R = Â_L ⋯ Â_1,  Â = (A + I) / 2 (지름길 연결 반영)
        rollout = ((a.mean(1) + eye) / 2) @ rollout
    roll = rollout[:, 0, 1:]
    return last.view(-1, grid, grid).cpu(), roll.view(-1, grid, grid).cpu()


def show_attention(models, data, path, n=6):
    x, y = data["test"]
    idx = torch.tensor([(y == c).nonzero()[0].item() for c in [0, 1, 3, 5, 7, 8]])[:n]   # 클래스별 한 장씩
    xb = x[idx.to(device)]
    rows = [("input", None)]
    for name, m in models:
        last, roll = attention_maps(m, xb)
        rows += [(f"{name}\nlast layer", last), (f"{name}\nrollout", roll)]
    fig, axes = plt.subplots(len(rows), n, figsize=(2 * n, 2.1 * len(rows)))
    img = xb.permute(0, 2, 3, 1).cpu()
    for r, (title, maps) in enumerate(rows):
        for c in range(n):
            ax = axes[r, c]
            ax.imshow(img[c], interpolation="bilinear")
            if maps is not None:
                mp = F.interpolate(maps[c][None, None], size=32, mode="bilinear")[0, 0]
                ax.imshow((mp - mp.min()) / (mp.max() - mp.min()), cmap="jet", alpha=0.5, interpolation="bilinear")   # 영상마다 0~1로
            if r == 0:
                ax.set_title(CLASSES[y[idx[c]].item()], fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_ylabel(title, fontsize=9)
    fig.suptitle("ViT-Tiny (patch 4, 100% data): [CLS] attention of the last layer vs attention rollout")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------
# 그래프
# ------------------------------------------------------------
STYLE = {("ResNet-18", "scratch"): ("tab:blue", "--"), ("ResNet-18", "pretrained"): ("tab:blue", "-"),
         ("ViT-Tiny", "scratch"): ("tab:red", "--"), ("ViT-Tiny", "pretrained"): ("tab:red", "-")}


def plot_data_size(res, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (arch, mode), (color, ls) in STYLE.items():
        accs = [res[run_name(arch, mode, f)]["test_acc"] for f in FRACS]
        ax.plot([f * 100 for f in FRACS], accs, ls, color=color, marker="o", label=f"{arch}, {mode}")
        for f, a in zip(FRACS, accs):
            ax.annotate(f"{a:.1f}", (f * 100, a), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=color)
    ax.set_xlabel("training data (%)  [100% = 45,000 images]")
    ax.set_ylabel("test accuracy (%)")
    ax.set_xticks([f * 100 for f in FRACS])
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_curves(res, path):
    fig, axes = plt.subplots(1, len(FRACS), figsize=(5 * len(FRACS), 4), sharey=True)
    for ax, f in zip(axes, FRACS):
        for (arch, mode), (color, ls) in STYLE.items():
            log = res[run_name(arch, mode, f)]
            ax.plot(range(1, EPOCHS + 1), log["val_acc"], ls, color=color, label=f"{arch}, {mode}")
        ax.set_title(f"{int(f * 100)}% data")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_patch(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for mode, ls in [("scratch", "--"), ("pretrained", "-")]:
        logs = [res[run_name("ViT-Tiny", mode, 1.0, p)] for p in PATCHES]
        axes[0].plot(PATCHES, [g["test_acc"] for g in logs], ls, color="tab:red", marker="o", label=mode)
        axes[1].plot(PATCHES, [g["time"] / 60 for g in logs], ls, color="tab:red", marker="o", label=mode)
    axes[0].set_ylabel("test accuracy (%)")
    axes[1].set_ylabel("training time (min)")
    for ax in axes:
        ax.set_xticks(PATCHES)
        ax.set_xticklabels([f"{p}x{p}\n({(32 // p) ** 2} tokens)" for p in PATCHES])
        ax.set_xlabel("patch size")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("ViT-Tiny, 100% data: patch size")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_name(arch, mode, frac, patch=4):
    return f"{arch}_{mode}_{int(frac * 100)}" + (f"_p{patch}" if arch == "ViT-Tiny" else "")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    data = load_cifar()
    print("train " + " / ".join(f"{int(f * 100)}%: {len(data[f][0])}" for f in FRACS) + f", val {len(data['val'][0])}, test {len(data['test'][0])}")

    res_path = os.path.join(OUT_DIR, "results.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    runs = [(a, m, f, 4) for f in FRACS for a in ["ResNet-18", "ViT-Tiny"] for m in ["scratch", "pretrained"]]
    runs += [("ViT-Tiny", m, 1.0, p) for p in PATCHES if p != 4 for m in ["scratch", "pretrained"]]
    vit_models = {}
    for arch, mode, frac, patch in runs:
        name = run_name(arch, mode, frac, patch)
        ckpt = os.path.join(OUT_DIR, f"{name}.pt")
        need_ckpt = arch == "ViT-Tiny" and frac == 1.0 and patch == 4     # 어텐션 맵용
        if name in res and (not need_ckpt or os.path.exists(ckpt)):
            print(f"[{name}] 이미 완료 - 건너뜀 (test {res[name]['test_acc']:.2f}%)")
            if need_ckpt:
                m = make_model(arch, "scratch", patch)            # 구조만 만들고 저장한 가중치를 불러옴
                m.load_state_dict(torch.load(ckpt, map_location=device))
                vit_models[mode] = m
            continue
        print(f"\n[{name}]")
        model, log = train(data, arch, mode, frac, patch)
        print(f"  → best epoch {log['best_epoch']}, val {log['val_best']:.2f}%, test {log['test_acc']:.2f}%, {log['time'] / 60:.1f} min")
        res[name] = log
        json.dump(res, open(res_path, "w"), indent=1)
        if need_ckpt:
            torch.save(model.state_dict(), ckpt)
            vit_models[mode] = model

    # 결과 표
    print(f"\n{'모델':<12}{'방식':<12}{'매개변수 수':>12}" + "".join(f"{int(f * 100):>8}%" for f in FRACS) + "   (테스트 정확도)")
    for arch in ["ResNet-18", "ViT-Tiny"]:
        for mode in ["scratch", "pretrained"]:
            logs = [res[run_name(arch, mode, f)] for f in FRACS]
            print(f"{arch:<12}{mode:<12}{logs[0]['params']:>12,}" + "".join(f"{g['test_acc']:>8.2f}%" for g in logs))
    print("\n[ViT 패치 크기] (100% 데이터, 테스트 정확도 / 학습 시간)")
    for mode in ["scratch", "pretrained"]:
        print(f"  {mode:<12}" + "".join(f"  {p}x{p}: {res[run_name('ViT-Tiny', mode, 1.0, p)]['test_acc']:.2f}% "
                                        f"({res[run_name('ViT-Tiny', mode, 1.0, p)]['time'] / 60:.1f}분)" for p in PATCHES))

    plot_data_size(res, os.path.join(OUT_DIR, "1_data_size.png"))
    plot_curves(res, os.path.join(OUT_DIR, "2_val_curves.png"))
    plot_patch(res, os.path.join(OUT_DIR, "3_patch_size.png"))
    show_attention([("scratch", vit_models["scratch"]), ("pretrained", vit_models["pretrained"])], data,
                   os.path.join(OUT_DIR, "4_attention.png"))