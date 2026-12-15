# GC10-DET 钢材表面缺陷检测：训练 → ONNX → INT8 量化 → 端侧部署

面向真实部署流程的目标检测作品集项目：在公开数据集 **GC10-DET**（2 300 张钢板表面缺陷图，10 类）上，用 YOLOv8n 跑通
**数据审计 → 训练（640 / 960 对比）→ ONNX 导出与数值对齐 → INT8 静态量化掉点评估 → CPU 延迟基线**，
下一步在 **Mac mini（Core ML / Apple 神经引擎）** 与 **RK3588 NPU（RKNN）** 上完成板端部署与实测。

> 最后更新：2026-12-15。所有数字均来自本仓库脚本的真实输出（`report/*.json`、`runs/detect/*/summary.json`），未做任何修改或外推。
> 这是单次实验（seed=0、单次数据划分）的结果，不是论文级结论；小类样本很少，波动大，引用时请注意。

---

## 1. 当前进度

| 阶段 | 状态 | 产出 |
|---|---|---|
| 数据审计（划分 / 类别分布 / 框尺寸） | ✅ 完成 | `report/data_audit.json` |
| 基线训练 640（YOLOv8n，80 epoch，patience 15） | ✅ 完成 | `checkpoints/gc10det-yolov8n-640-best.pt` |
| 对比训练 960（batch 8） | ✅ 完成 | `checkpoints/gc10det-yolov8n-960-best.pt` |
| ONNX 导出（opset 12 / 17）+ 与 PyTorch 输出对齐 | ✅ 完成 | `report/export_*.json`、`report/bench_*.json` |
| INT8 静态量化（PTQ）与掉点评估 | ✅ 完成（发现检测头量化失效问题） | `report/quant_*.json`、`report/bench_cpu_int8_*.json` |
| 纯 CPU（ONNX Runtime）延迟基线 | ✅ 完成 | `report/bench_cpu_*.json` |
| Core ML 转换 + Mac mini / iPhone 实测 | ⬜ 待做（脚本已写好，**未在 Mac 上验证**） | `scripts/export_coreml.py` |
| RK3588（RKNN）转换 + 板端实测 | ⬜ 待做（开发板尚未购买） | — |

---

## 2. 结果速览

### 2.1 数据集审计（`python scripts/audit_data.py`）

| 项 | 数值 |
|---|---|
| 图像 | 2 300 张，全部 2048×1000 灰度图（train 1 840 / valid 230 / test 230） |
| 标注框 | 3 563 个（train 2 848 / valid 349 / test 366） |
| 缺失标签 / 孤立标签 / 坏行 | 0 / 0 / 0 |
| 空标签（纯背景图） | train 7、test 1 |
| 类别框数 | silk_spot 884、oil_spot 569、welding_line 513、water_spot 354、inclusion 347、punching_hole 329、crescent_gap 265、waist_folding 143、rolled_pit 85、crease 74 |
| 类别不均衡 | 最大 / 最小 = **11.9 倍**（silk_spot / crease） |
| 框面积占比 | 中位数 3.48%；< 1% 占 31.1%；< 0.25% 占 11.0%（大图小目标） |

测试集（230 图 / 366 框）**全程不参与训练和选模型**，只用于最终评估。

### 2.2 训练与测试集指标（YOLOv8n，ImageNet 预训练权重，seed=0）

| 模型 | 输入 | batch | 实跑轮数 / 最佳轮 | 耗时（约） | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|---|
| `baseline-640` | 640 | 16 | 70 / 55（早停） | 稳态 20.2 s/轮，共约 25 min（含 2 次续跑） | **0.710** | **0.637** | **0.7087** | **0.3685** |
| `baseline-960` | 960 | 8 | 79 / 64（早停） | 稳态约 44 s/轮，共约 48 min（含 1 次续训） | 0.720 | 0.635 | 0.7132 | 0.3678 |

> 硬件：RTX 4060 Laptop 8 GB（Windows 11），训练显存 640 约 4.2 GB、960 约 4.5 GB，温度 86–88 °C（撞温控线降频，不影响正确性但影响速度）。

**分 960 对比的结论：没有收益。** mAP50-95 持平（0.3685 → 0.3678），mAP50 只差 0.0045（小于单次实验的波动，不能算提升），
推理耗时却从 1.48 ms 涨到 2.71 ms（GPU，单图约 1.8 倍）；边缘侧 960 的计算量约是 640 的 2.25 倍。
分类型看，960 主要改善了 `inclusion`（mAP50 0.275 → 0.341）、`silk_spot`（0.532 → 0.594）、`welding_line`（0.881 → 0.971），
但 `waist_folding`（0.932 → 0.814）、`crease`（0.227 → 0.165）变差。**所以后续部署统一用 640 模型**；小类/小目标如果继续做，方向应是切图（SAHI 类）或 QAT，而不是单纯拉高分辨率。

### 2.3 各类 mAP（test 集）

| 类别 | test 框数 | 640 mAP50 | 640 mAP50-95 | 960 mAP50 | 960 mAP50-95 |
|---|---|---|---|---|---|
| crease | 11 | 0.227 | 0.106 | 0.165 | 0.083 |
| crescent_gap | 34 | 0.952 | 0.580 | 0.963 | 0.598 |
| inclusion | 30 | 0.275 | 0.087 | 0.341 | 0.110 |
| oil_spot | 53 | 0.495 | 0.201 | 0.483 | 0.226 |
| punching_hole | 41 | 0.925 | 0.524 | 0.912 | 0.518 |
| rolled_pit | 1 | 1.000（仅 1 框，不可信） | 0.500 | 1.000 | 0.433 |
| silk_spot | 107 | 0.531 | 0.235 | 0.594 | 0.247 |
| waist_folding | 10 | 0.932 | 0.474 | 0.814 | 0.482 |
| water_spot | 29 | 0.868 | 0.521 | 0.890 | 0.509 |
| welding_line | 50 | 0.881 | 0.456 | 0.971 | 0.472 |

弱类集中在 `inclusion`、`crease`、`oil_spot`、`silk_spot`，与 §2.1 的长尾分布一致（crease 仅 11 个 test 框，数值极不稳定）。

### 2.4 实验产物与硬件分工

同一份 `baseline-640` 权重下，本仓库已验证的指标（Windows 11，CPU 为 Ryzen 9 8945HS）：

| 格式 | 文件 | 体积 | 推理后处理 | 测试集 mAP50 | mAP50-95 | 延迟 |
|---|---|---|---|---|---|---|
| PyTorch FP32（GPU） | `best.pt` | 6.2 MB | 模型内含 NMS | 0.7087 | 0.3685 | 单图推理 1.48 ms（Ultralytics 计时） |
| ONNX FP32 opset 12 | `models/gc10det-yolov8n-640.onnx` | 12.78 MB | 模型外（脚本内 decode + NMS） | 同上（数值对齐） | 同上 | ORT CPU 推理 24.9 ms / 端到端 31.1 ms（一次测量） |
| ONNX FP32 opset 17 | `models/gc10det-yolov8n-640-opset17.onnx` | 12.78 MB | 同上 | —（仅用于量化） | — | ORT CPU 推理 29.6 ms / 端到端 35.4 ms（与上一行同时段不同负载） |
| ONNX INT8 全模型 | `models/gc10det-yolov8n-640-opset17-int8.onnx` | 3.59 MB | 同上 | **0.000（失效）** | 0.000 | 推理 16.6 ms / 端到端 21.3 ms（但输出全 0，无意义） |
| ONNX INT8（仅主干+颈部，检测头保 FP32） | `models/gc10det-yolov8n-640-opset17-int8-headfp32.onnx` | 6.23 MB | 同上 | **0.5949** | **0.2833** | 推理 26.8 ms / 端到端 32.5 ms |

- 端到端 = 预处理（letterbox、BGR→RGB、/255）+ 推理 + decode/NMS，batch=1，50 次的中位数；CPU 两次测量受后台训练占用影响，量级一致。
- PyTorch(CUDA) 与 ONNX Runtime(CPU) 在**同一输入张量**上原始输出最大绝对误差 0.63（输出为 0–640 像素量级坐标，**相对约 0.1%**）；解码后的检出数 3 张图完全一致（1/1、2/2、2/2）。
- **INT8 量化两个坑（见 §6）**：全模型直接 PTQ 会让所有类别分数变成 0；只有把检测头排除在量化之外才可用，但 mAP50 −0.114（−16%）、mAP50-95 −0.085（−23%）、召回 −0.126，是目前最大的精度损失点。
- x86 CPU 上"检测头留 FP32"的 INT8 几乎没有加速（26.8 vs 28.5 ms），收益主要在未来 NPU（RKNN / 昇腾）上；PC 侧 PTQ 只是用来提前量出"量化会掉多少点"。

---

## 3. 仓库结构

```
steel-defect-detection/
├─ README.md
├─ requirements.txt              # 不含 torch（按平台单独安装，见 §4）
├─ configs/gc10det.yaml          # 10 类定义；path 由脚本运行时改写为绝对路径
├─ checkpoints/                  # 两个最佳权重（入库，供 Mac / 其他机器直接使用）
│  ├─ gc10det-yolov8n-640-best.pt
│  └─ gc10det-yolov8n-960-best.pt
├─ scripts/
│  ├─ fetch_gc10det.py           # 从 Hugging Face 镜像下载 YOLO 格式数据集（可断点续传）
│  ├─ gc10_utils.py              # 数据路径解析工具（跨 Windows/macOS 共用）
│  ├─ audit_data.py              # 数据审计 -> report/data_audit.json
│  ├─ train.py                   # 训练 + test 集独立评估（支持 --resume、STOP.flag 优雅停）
│  ├─ export_onnx.py             # 导出 ONNX + 校验 -> report/export_*.json
│  ├─ bench_ort.py               # PyTorch vs ORT 数值对齐 + 延迟
│  ├─ bench_onnx_cpu.py          # 纯 ONNX Runtime CPU 延迟（不依赖 PyTorch，Mac 也能跑）
│  ├─ quant_ptq.py               # INT8 静态量化（QDQ）+ test 集评估
│  ├─ export_coreml.py           # Core ML 导出 + 测速（仅 macOS，未实跑验证，见 §5）
│  └─ progress.py                # 训练进度页 report/progress.html（可选）
└─ report/                       # 只提交小 JSON；日志 / html 被 .gitignore 忽略
   ├─ data_audit.json
   ├─ export_*.json  bench_*.json  bench_cpu_*.json  quant_*.json
```

**不入库（每个机器本地生成，`.gitignore` 已忽略）**：`data/`（数据集约 930 MB）、`weights/`（YOLOv8n 预训练权重）、
`models/`（导出的 ONNX / mlpackage，可一条命令重新导出）、`runs/`（训练日志、曲线、混淆矩阵）、`report/*.log`、`report/*.html`。

---

## 4. 复现步骤

> 约定：**所有命令都在仓库根目录执行**（脚本会自动切到仓库根，不依赖当前目录）。Windows 下建议用普通 PowerShell/cmd，Git Bash 注意 §6 第 3 条。

### 4.1 环境

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1 torchvision==0.29.1
# macOS (Apple Silicon):
# source .venv/bin/activate
# pip install torch torchvision

pip install -r requirements.txt
```

实测环境：Windows 11、Python 3.13、torch 2.14.1+cu126、ultralytics 8.4.237、onnx 1.23.2、onnxruntime 1.32.0、RTX 4060 Laptop 8 GB（8 GB 显存足够 640/batch16 和 960/batch8）。
macOS 上若某个固定版本没有轮子，去掉 `==版本号` 装最新即可，ONNX / CPU 相关脚本无平台依赖（`export_coreml.py` 除外）。

### 4.2 数据

```bash
python scripts/fetch_gc10det.py --out data/gc10det --workers 8    # 约 930 MB，2300 张，断点续传
python scripts/audit_data.py                                      # 应得到 §2.1 的数字
```

- 默认走 `https://hf-mirror.com`（数据集 `dronefreak/GC10-DET`，YOLO 目录结构）。网络能直连 Hugging Face 时，把脚本里的 `ENDPOINT` 改成 `https://huggingface.co`。
- 数据集也可手动放到 `data/gc10det/`（含 `images/{train,valid,test}`、`labels/{train,valid,test}`、`data.yaml`），或用环境变量 `GC10_DET_DIR` 指向任意目录。
- `configs/gc10det.yaml` 里的 `path` 会在运行时被 `scripts/gc10_utils.py` 改写为绝对路径并写到 `runs/_gc10det_resolved.yaml`，**不需要手动改 yaml**。

### 4.3 训练

```bash
# 需要 weights/yolov8n.pt（预训练权重，未入库）。有网时 Ultralytics 会自动下载，也可手动放：
#   https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt
YOLO_OFFLINE=1 python scripts/train.py --name baseline-640 --imgsz 640 --batch 16
YOLO_OFFLINE=1 python scripts/train.py --name baseline-960 --imgsz 960 --batch 8
```

- 默认 80 epoch、patience 15、seed 0、`--device` 自动选择（Windows 用 CUDA，Mac 会选 MPS/CPU；也可手动 `--device cpu`）。
- `YOLO_OFFLINE=1` 让 Ultralytics 不去访问网络（否则某些功能会尝试从 GitHub 下模型，离线时直接报错）。
- 训练完自动在 test 集评估（best.pt）并写 `runs/detect/<name>/summary.json`（含 test 指标、各类 AP、速度、参数）。
- **优雅停止 / 续训**：训练目录下 `touch STOP.flag`（Windows 可直接新建空文件 `steel-defect-detection/STOP.flag`）→ 当前 epoch 跑完、存 `last.pt` 后正常退出；再执行
  `YOLO_OFFLINE=1 python scripts/train.py --name baseline-640 --resume` 即从 `last.pt` 续训（imgsz/batch 自动沿用 checkpoint）。
  不要在训练中途强杀进程或挂起进程（见 §6 第 6 条）。跨机器（Windows checkpoint → Mac 续训）会因为 checkpoint 里记录的绝对数据路径不同而失败，**续训只在同一台机器上做**；换机器请直接用 `checkpoints/*.pt` 或重新训练。

### 4.4 导出 ONNX 与数值对齐

```bash
# 部署/对比用（opset 12，不带内置 NMS）
python scripts/export_onnx.py --weights checkpoints/gc10det-yolov8n-640-best.pt --imgsz 640 --out models/gc10det-yolov8n-640.onnx
# 量化必须用 opset ≥ 13（见 §6）
python scripts/export_onnx.py --weights checkpoints/gc10det-yolov8n-640-best.pt --imgsz 640 --opset 17 --out models/gc10det-yolov8n-640-opset17.onnx

# PyTorch(CUDA/CPU) vs ONNX Runtime(CPU) 输出对齐 + 延迟
python scripts/bench_ort.py --weights checkpoints/gc10det-yolov8n-640-best.pt --onnx models/gc10det-yolov8n-640.onnx --imgsz 640
```

### 4.5 INT8 静态量化（PC 侧，用来预估板端量化掉点）

```bash
# 1) 全模型量化：能跑通，但精度归零（这是要记录的坑，不是脚本坏了）
python scripts/quant_ptq.py --onnx models/gc10det-yolov8n-640-opset17.onnx --imgsz 640 --n-calib 200

# 2) 检测头保留 FP32（节点名前缀 /model.22），这才是可用版本
python scripts/quant_ptq.py --onnx models/gc10det-yolov8n-640-opset17.onnx --imgsz 640 --n-calib 200 \
    --exclude-prefix /model.22 --out models/gc10det-yolov8n-640-opset17-int8-headfp32.onnx
```

Git Bash 下必须加 `MSYS_NO_PATHCONV=1`，否则 `/model.22` 会被转换成 Windows 路径导致排除不生效（PowerShell / macOS / cmd 不需要）。
Windows 下若省略 `--images-dir`，默认取 `<数据集>/images/train`；也可以手动指定 `--images-dir data/gc10det/images/train`。

### 4.6 纯 CPU 延迟（不依赖 PyTorch，Mac 上可直接跑）

```bash
python scripts/bench_onnx_cpu.py --onnx models/gc10det-yolov8n-640.onnx --imgsz 640
python scripts/bench_onnx_cpu.py --onnx models/gc10det-yolov8n-640-opset17-int8-headfp32.onnx --imgsz 640 \
    --out report/bench_cpu_int8_headfp32.json
```

---

## 5. 在 Mac mini 上继续（接手说明，先看这节）

**分工**：训练、ONNX 导出、INT8 量化都在 Windows + 4060 那台机上做（已完成）；**Mac mini 只负责 Apple 端**：
Core ML 转换与量化、Mac 上的延迟基准、iPhone 真机验证。`coremltools` 不支持 Windows，所以这一步只能在 Mac 上做。
另一个作用：以后所有改动都通过 GitHub 同步，Mac 不需要 Windows 那台机器的聊天记录或本地文件。

### 5.1 Mac mini 首次上手

首次 clone 用 HTTPS 即可（公开仓库，不需要登录）：

```bash
git clone https://github.com/lzzzzz14/steel-defect-detection.git
cd steel-defect-detection
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
pip install "coremltools>=8.0"
```

**配置 SSH（只在需要 push 时做一次）**：GitHub 早已停用账号密码推送，也不要用 PAT，用本机 SSH key：

```bash
# 1) 生成 Mac 专用密钥（无口令）；已有 ~/.ssh/id_ed25519 的可跳过这步
ssh-keygen -t ed25519 -C "你的邮箱" -f ~/.ssh/id_ed25519_github -N ""
cat ~/.ssh/id_ed25519_github.pub
# 2) 复制输出的整行（ssh-ed25519 开头），打开 https://github.com/settings/ssh/new
#    → Key type: Authentication Key → 粘贴 → Add SSH key
# 3) 若 22 端口不通（国内宽带常见），在 ~/.ssh/config 追加：
#    Host github.com
#        HostName ssh.github.com
#        Port 443
#        User git
#        IdentityFile ~/.ssh/id_ed25519_github
#        IdentitiesOnly yes
# 4) 验证：看到 "Hi lzzzzz14! You've successfully authenticated" 即成功
ssh -T git@github.com
# 5) 若最初用 HTTPS clone 的，把 remote 换成 SSH（之后 push/pull 都不用输密码）
git remote set-url origin git@github.com:lzzzzz14/steel-defect-detection.git
```

> 公钥可以公开（贴到 GitHub、写进 README 都没关系）；私钥 `~/.ssh/id_ed25519_github` 绝不要发给任何人或放进仓库。

取数据（Core ML 脚本默认用 `data/gc10det/images/test` 的第一张图做探针；也可以自己 `--image` 指定一张图）：

```bash
python scripts/fetch_gc10det.py --out data/gc10det --workers 8
```

### 5.2 第一件要做的事：转 Core ML 并测速

```bash
# 可选：先导出 ONNX 用于和 Core ML 做原始输出对比（CPU，约几十秒）
python scripts/export_onnx.py --weights checkpoints/gc10det-yolov8n-640-best.pt --imgsz 640 --out models/gc10det-yolov8n-640.onnx

# 转 Core ML + 与 ONNX 对比 + 测延迟；compute-units 可选 all / cpu / cpu_ne / gpu
python scripts/export_coreml.py \
  --weights checkpoints/gc10det-yolov8n-640-best.pt \
  --imgsz 640 \
  --out models/gc10det-yolov8n-640.mlpackage \
  --onnx models/gc10det-yolov8n-640.onnx \
  --compute-units all
```

- 产出：`models/gc10det-yolov8n-640.mlpackage` + `report/coreml_gc10det-yolov8n-640.json`（输入输出签名、体积、与 ONNX 的最大绝对误差、检出数、预处理/predict/后处理/端到端延迟）。
- **注意：`export_coreml.py` 是按 coremltools 8.x / Ultralytics 8.4 的 API 写的第一版，Windows 上装不了 coremltools，因此从未实际运行过。** 首次运行报错属于预期：把完整报错贴出来（或让 Mac 上的 AI 助手直接改），再把修好的脚本 push 回来即可。
- 可直接在 Mac 上对照的数字：`python scripts/bench_onnx_cpu.py --onnx models/gc10det-yolov8n-640.onnx --imgsz 640`（同一份 ONNX 在 Mac CPU 上的延迟，可与 Windows CPU 的 31–35 ms 对比）。

### 5.3 Mac 上后续待办（按优先级）

- [ ] 跑通 640 的 Core ML 转换 + 测速 + ONNX 对比，在 README §2.4 增加一行"Core ML（Mac mini，all/cpu_ne）"；
- [ ] 量化对比：FP16（Core ML 默认）与 INT8（`coremltools.optimize.coreml.linear_quantize_weights` 调色板量化，或 Ultralytics `int8=True, data=...` 校准）；
      记录体积、Mac 延迟、mAP 变化（mAP 需要把 Core ML 输出接到 `bench_ort.decode_onnx` 再与标注比对，脚本尚未写，可新增 `scripts/eval_coreml.py`）；
- [ ] iPhone 真机：用 Xcode 写一个最小 Swift demo（Vision / CoreML 直接推理）免费签名装到手机，测单帧 ms；
      需要的信息：**iPhone 型号 + iOS 版本**、**Mac mini 芯片与内存**（M1/M2/M4？8/16/24 GB？）——麻烦在 README 或提交信息里补一下；
- [ ] （可选）Core ML 版本的 mAP 评估脚本，把"量化掉多少点"做完整；
- [ ] 把以上结果写进 README 并 push。

### 5.4 两边的约束（不要违反）

- **只使用公开数据集 GC10-DET**；不要把单位现场照片、工牌、设备资料等任何非公开数据放进仓库或 report。
- 训练只在 Windows + 4060 上做（Mac 的 MPS 训练更慢，不必尝试）；Mac 只做转换、推理、轻量评估。
- 权重、数据、导出模型不入库；唯一入库的二进制是 `checkpoints/` 下的两个 best.pt。不要把 `models/`、`runs/`、`report/*.log` 加进 git。
- 另一个项目"奶茶审批 PWA"的 token、邮箱、数据与本仓库无关，不要混进来。
- **所有修改都走 GitHub**：开工前 `git pull`，收工前 `git add -A && git commit -m "..." && git push`。
  提交前检查 `git status` 和 `git diff --cached --stat`，确认没有把数据/模型/日志/本机路径带进去。

---

## 6. 踩过的坑与经验

1. **ONNX opset < 13 不能做 INT8 量化**：opset 12 的 `DequantizeLinear` 不支持 `axis`，ORT 静态量化能生成模型，但加载直接 `INVALID_GRAPH`。做法：部署用 opset 12，量化单独导一份 opset 17 的。
2. **全模型 PTQ 会让 YOLOv8 检测头输出全 0**：Sigmoid 之后的类别分数被量化成 0，mAP50 从 0.709 掉到 0.000（原始输出里只有框坐标还正常）。把检测头节点排除（`--exclude-prefix /model.22`）后恢复为 mAP50 0.595，但召回从 0.637 降到 0.511。后续方向：QAT，或量化感知更好的 RKNN 混合精度（板端再验证）。
3. **Git Bash 的路径自动转换**：`--exclude-prefix /model.22` 会被 MSYS 改成 `C:/Program Files/Git/model.22`，排除静默失效、量化结果还是全零。Git Bash 下加 `MSYS_NO_PATHCONV=1`。
4. **Ultralytics 的 AMP 自检会联网下载模型**：离线环境开 `amp=True` 会报错，所以 `train.py` 默认关闭 AMP（`--amp` 才开）；同时跑训练前设 `YOLO_OFFLINE=1`。
5. **相对路径产物嵌套**：`--project` 给相对路径时 Ultralytics 会按 cwd 再套一层目录。现在 `train.py` 先把相对路径按仓库根解析成绝对路径，产物固定落在 `runs/detect/<name>`。
6. **训练进程会被外部终止（不是硬件故障）**：本次 640（epoch 10）和 960（epoch 65）各出现 1 次无报错、无 traceback 的中途消失，GPU 同时归零，日志停在某个 iter 中间；Win 事件日志里除了一条与"进程被杀"同时出现的 `nvlddmkm 153` 之外没有任何系统/驱动/Defender 记录（12:44 我还主动终止过一次，同样只留下这条伴随日志，说明它是结果不是原因）。960 从 `last.pt` 续训后零报错跑完，说明不是代码或显卡故障，**最可能是任务被外部回收/停止**。应对：`train.py` 每个 epoch 结束都写 `last.pt`，断了就 `--resume`；不要用"挂起进程"当暂停（GPU 停在执行中间状态，不是正规用法），用 `STOP.flag` + `--resume`。
7. **`configs/gc10det.yaml` 的 `path` 不能写相对路径**：Ultralytics 会相对它自己的 `datasets_dir` 解析，而不是 yaml 所在目录。统一由 `gc10_utils.resolve_data_yaml()` 写成绝对路径到 `runs/_gc10det_resolved.yaml`。
8. **CPU 线程/后台负载会影响延迟数字**：同一模型两次测（后台跑着训练 vs 空闲）推理中位数 24.9 vs 28.5 ms；比较延迟要在同一台机、相近负载下测，并记录 CPU 型号。
9. **960 分辨率不是免费午餐**：mAP 没涨，时长和显存都涨（4.46 GB、约 44 s/轮），边缘侧更贵。写进 README 是作为一个反例证据，而不是"更大的输入更好"。

---

## 7. 数据来源与许可

- **数据集**：GC10-DET（钢板表面缺陷，10 类，2 294 张 2048×1000 灰度图）。官方发布仓库为 `lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets`；
  本仓库通过 Hugging Face 上的 YOLO 格式重新打包版 `dronefreak/GC10-DET` 下载，上传者标注 **CC-BY-4.0**。
  原始数据的许可以官方仓库/原论文为准，**商用前需向原作者或官方仓库确认**；本仓库仅用于学习与作品集展示。
- **预训练权重**：Ultralytics `yolov8n.pt`（未入库）；代码依赖 `ultralytics`（AGPL-3.0）。若将本流程用于闭源商业交付，需注意 YOLO 系列的 AGPL 许可，或改用 Apache-2.0 模型（如 D-FINE 等）。
- **本仓库代码**：目前未附 LICENSE 文件（默认保留所有权利）；如需指定开源许可（如 MIT），在提交里说明即可。

---

## 8. 硬件与已知限制

- 开发机：Windows 11、RTX 4060 Laptop 8 GB、32 GB 内存、Ryzen 9 8945HS；没有多 GPU 环境。
- 训练全程 GPU 86–88 °C（软件温控降频状态），单轮时间因此偏保守。
- 单次实验（seed=0、单次划分、无重复交叉验证），小类（crease 11 个 test 框、rolled_pit 1 个 test 框）数字不要当稳定结论。
- ONNX 导出的是 **无 NMS 的原始检测头输出** `[1, 14, 8400]`，后处理在 `scripts/bench_ort.py` 的 `letterbox_rgb / decode_onnx / nms_numpy` 里，可直接作为部署参考实现。
- 尚未完成：Core ML（Mac / iPhone 实测）、RKNN / RK3588（板子未购）、960 模型的 ONNX 导出与量化。
