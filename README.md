# sar-large-infer

面向商业航天（星上边缘 AI 在轨实时处理 / 遥感解译平台）与微波遥感方向的 **Sentinel-1 C 波段 SAR 物理辐射预处理（后向散射系数 $\sigma^0$、波长 $\lambda \approx 5.55\text{ cm}$、本地入射角 $\theta$）、从零实现相干斑抑制、大幅面带投影 GeoTIFF 二维高斯无缝滑窗解译、连通域水体/洪涝矢量化（GeoJSON $\text{km}^2$ 统计）与 ONNX FP16/INT8 轻量化部署**开源工程管线。

![Sentinel-1 C-Band SAR Physical Calibration, Speckle Suppression, Seamless GeoTIFF Segmentation & Edge ONNX Quantization](assets/sentinel1_sar_pipeline_showcase.png)

---

## 一、设计目标与核心工程特性

1. **微波遥感物理辐射定标与相干斑抑制（`sar_infer.physics`）**
   - **安全辐射域转换与入射角校正**：支持后向散射系数 $\sigma^0$ 线性功率域与分贝域（$\sigma^0_{\text{dB}} = 10\log_{10}\sigma^0$）双向无警告安全转换（自动掩膜非正值 `<= 0`、`NaN` 与 `±Inf` 并执行动态范围标准化），内置本地入射角 $\theta$ 余弦辐射归一化 $\sigma^0_{\text{corr}} = \sigma^0 \cdot (\cos\theta_{\text{ref}} / \cos\theta)^p$（Sentinel-1 C 波段中心频率 $5.405\text{ GHz}$，波长 $\lambda = 5.55\text{ cm}$，IW 模式标称参考入射角 $\theta_{\text{ref}} = 36.5^\circ$）。
   - **双极化物理特征构造**：自动识别输入栅格域（线性 $\sigma^0$ 或分贝域 GeoTIFF），统一构建 `[VV_dB, VH_dB, VH_dB - VV_dB]` 三通道归一化张量（交叉极化比 $10\log_{10}(\sigma^0_{\text{VH}}/\sigma^0_{\text{VV}})$）及星载水体假彩色合成图。
   - **零外部 SAR 库依赖的三种经典相干斑滤波器**：严格在线性强度域（满足乘性相干斑统计模型 $I = \sigma^0 \cdot u$）从零实现**局部最小均方误差 Lee 滤波**、**径向指数阻尼 Frost 滤波**（向量化精确核 $\exp(-K \cdot C_I^2 \cdot r)$）与 **4 方向（$0^\circ/45^\circ/90^\circ/135^\circ$）边缘对齐半窗精炼 Lee（Refined Lee）滤波**，配套同质区等效视数（$\text{ENL} = \mu^2 / \sigma^2$）与水陆岸线边缘保持指数（$\text{EPI}$）定量评估函数。

2. **大幅面带投影 GeoTIFF 流式无缝滑窗与地球椭球面积矢量化（`sar_infer.geotiff`）**
   - **恒定低内存分窗流式读写**：基于 `rasterio.windows.Window` 分块流式读取双极化波段（当启用在线相干斑滤波时自动附加 `halo` 邻域护边以消除滤波分块跳变），采用**二维可分离高斯（2D Gaussian）或升余弦汉宁（2D Hanning）单位分解权重窗**对重叠切片概率场加权融合，彻底消除大幅面拼接缝（连续场拼接误差 `< 1e-6`）。
   - **严格继承原始空间参考与仿射变换**：输出二值掩膜与概率 GeoTIFF 逐位继承输入影像的 `CRS` 坐标系与 `Affine` 六参数仿射变换矩阵（误差 `< 1e-12`），同时支持磁盘路径与内存流 `rasterio.io.MemoryFile`。
   - **双坐标系自适应 $\text{km}^2$ 矢量化**：将提取的水体/洪涝连通域自动矢量化为符合 RFC 7946 右手定则的 `GeoJSON` 多边形（含内孔洞扣除）；针对地理坐标系（如 `EPSG:4326`）自动调用 `pyproj.Geod(ellps="WGS84")` 计算精确椭球测地面积，针对投影坐标系（如 `EPSG:32650`）按线性单位换算平面面积，自动滤除小于最小像素数或最小面积（$\text{km}^2$）的相干斑碎斑。

3. **星上边缘轻量化架构与多后端 ONNX 量化部署（`sar_infer.models` & `sar_infer.deploy`）**
   - **标准骨干 vs. 星上算力受限轻量化骨干**：纯 PyTorch 零外网预训练下载实现标准 `ResNet34UNet`（`24.44M` 参数）与面向星上载荷边缘推理的深度可分离倒残差 + SE 注意力轻量化 `MobileNetV3UNet`（仅 **`1.82M`** 参数，参数量压缩 **`13.45×`**）。
   - **全算子确定性跨引擎兼容**：采用基于 `Clip(0, 6)` 的导出友好型 `ExportableHardswish` / `ExportableHardsigmoid`，单份计算图同时兼容 **TorchScript**、**ONNX Runtime（`FP32` / `FP16` / `INT8 Dynamic` / `INT8 Static QDQ`）** 以及无 ORT 环境下的 **OpenCV DNN（`cv2.dnn.readNetFromONNX`）**，推理概率与 PyTorch 原图最大绝对偏差 `< 1.5e-5`。

---

## 二、管线架构

```mermaid
flowchart LR
    A["Sentinel-1 双极化 GeoTIFF<br/>VV / VH (C-band λ=5.55cm, θ)"] --> B["物理辐射定标 & 相干斑抑制<br/>σ⁰ 线性/dB 安全转换 + Refined Lee"]
    B --> C["双极化三通道特征张量<br/>VV_dB, VH_dB, VH−VV 极化比"]
    C --> D["边缘轻量化分割推理引擎<br/>MobileNetV3-UNet / ONNX FP16·INT8"]
    D --> E["2D 高斯/汉宁权重重叠滑窗<br/>严格继承原始 CRS 与 Affine 矩阵"]
    E --> F["连通域碎斑滤除与 GIS 交付<br/>掩膜 GeoTIFF + 椭球面积 km² GeoJSON"]
```

---

## 三、公开数据集实测结果（`Sen1Floods11 v1.1 HandLabeled`）

### 3.1 数据集严格隔离审计与训练配置

采用国际权威真实洪涝雷达遥感公开基准 **`Sen1Floods11 v1.1 HandLabeled`**（Google Cloud Storage 官方源 `gs://sen1floods11/v1.1/data/flood_events/HandLabeled`，共 `431` 景 `512×512` 真实 Sentinel-1 IW 双极化 `VV/VH` $\sigma^0$ 切片）：
- **零泄漏三集隔离**：严格遵循官方 `flood_train_data.csv`（`252` 景）、`flood_valid_data.csv`（`89` 景）、`flood_test_data.csv`（`90` 景）划分，经文件名集合交集核验 `train ∩ val = 0`、`train ∩ test = 0`、`val ∩ test = 0`。
- **统一训练协议**：`40` 轮混合精度（AMP FP16），`AdamW (lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR`，损失函数为忽略无效边界像素（`-1`）的 `0.5 × WeightedCE + 0.5 × SoftDice`；**模型权重选择仅依据 `val` 验证集最高 `Water IoU`**，`INT8 Static QDQ` 校准仅抽取 `val` 集 `64` 个切片，`90` 景 `test` 测试集全程零接触隔离评测（完整训练曲线见 [benchmarks/sen1floods11_train_history.json](benchmarks/sen1floods11_train_history.json)）。

### 3.2 星上边缘轻量化与 ONNX 量化帕累托对比表（90 景隔离 `test` 测试集）

全部指标与延迟数据直接溯源于 [benchmarks/sen1floods11_pareto_benchmark.json](benchmarks/sen1floods11_pareto_benchmark.json)（单景输入 `1×3×512×512`，预热 10 次 + 连续计时 50 次取中位数；云端边缘 CPU 基准环境为 Google Colab Cloud VM `Intel(R) Xeon(R) CPU @ 2.20GHz, 2 Threads` + `ONNX Runtime 1.32.0`，CUDA GPU 基准环境为 `NVIDIA GeForce RTX 4050 Laptop GPU`）：

| 模型与部署精度方案 | 参数量 | 模型体积 (MB) | 测试集 Water IoU | 测试集 Water F1 | mIoU | OA | 边缘 CPU 单景耗时 (ms) | CUDA GPU 单景耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ResNet34-UNet` (`PyTorch FP32`) | `24.44M` | `93.38` | `67.30%` | `80.46%` | `81.03%` | `95.27%` | `1295.8` | `15.05` |
| `ResNet34-UNet` (`ONNX FP32`) | `24.44M` | `93.21` | `67.30%` | `80.46%` | `81.03%` | `95.27%` | `957.2` | `15.05` |
| `MobileNetV3-UNet` (`PyTorch FP32`) | **`1.82M`** | `7.13` | **`67.78%`** | **`80.79%`** | **`81.36%`** | **`95.43%`** | `711.4` | `23.22` |
| `MobileNetV3-UNet` (`ONNX FP32`) | **`1.82M`** | `6.97` | **`67.78%`** | **`80.79%`** | **`81.36%`** | **`95.43%`** | `300.0` | `23.22` |
| `MobileNetV3-UNet` (`ONNX FP16`) | **`1.82M`** | **`3.56`** (`26.2×`↓) | `67.77%` | `80.79%` | `81.35%` | `95.42%` | `292.7` | **`18.52`** |
| `MobileNetV3-UNet` (`ONNX INT8 Dynamic`) | **`1.82M`** | **`1.97`** (`47.4×`↓) | **`67.79%`** | **`80.80%`** | `81.35%` | `95.41%` | `490.3` | — |
| `MobileNetV3-UNet` (`ONNX INT8 Static QDQ`) | **`1.82M`** | **`2.04`** (`45.6×`↓) | `67.32%` | `80.47%` | `81.11%` | `95.39%` | **`227.1`** (`4.22×`↑) | — |

> **关键工程结论**：
> 1. **星上存储与上注带宽收益**：`MobileNetV3-UNet` 相比 `ResNet34-UNet` 参数量从 `24,438,594` 降至 `1,816,842`（缩减 **`13.45×`**），在 `252` 景真实 SAR 洪涝训练规模下具备更优的抗过拟合能力（测试集 `Water IoU` 达 `67.78%` vs. `67.30%`）；经 `ONNX FP16` 与 `INT8 Static QDQ` 量化后模型体积分别降至 **`3.56 MB`**（压缩 `26.2×`）与 **`2.04 MB`**（压缩 **`45.6×`**），非常适合商业遥感卫星在轨软件定义载荷通过测控链路上注更新模型权重。
> 2. **在轨推理吞吐与数值一致性**：`ONNX FP32` 与 PyTorch 原图全测试集概率最大绝对误差仅 `1.5e-5`；`ONNX INT8 Static QDQ` 在仅损失 `0.46` 个百分点 `Water IoU`（`67.78% → 67.32%`）的前提下，将边缘 CPU 单景 `512×512` 推理耗时从 `ResNet34-UNet` 的 `1295.8 ms`（PyTorch）/ `957.2 ms`（ONNX）压缩至 **`227.1 ms`**（提速 **`4.22× ~ 5.71×`**）。

### 3.3 真实测试集样景相干斑抑制与无缝滑窗矢量化实测

在隔离测试集洪涝样景 `Sri-Lanka_713926`（`EPSG:4326`，导出矢量见 [benchmarks/sen1floods11_test_sample_water.geojson](benchmarks/sen1floods11_test_sample_water.geojson)）上的端到端实测：
- **线性强度域相干斑抑制（$7\times 7$ 窗口）**：岸线局部 ROI 同质区等效视数 `ENL` 由原始 SAR 影像的 **`5.6`** 提升至 **`50.6`**（Lee）、**`37.4`**（Frost）与 **`41.1`**（Refined Lee）；同时方向自适应 `Refined Lee` 取得最高岸线边缘保持指数 **`EPI = 0.716`**（显著优于常规 Lee 的 `0.579` 与 Frost 的 `0.561`）。
- **无缝滑窗与椭球面积矢量化**：采用 `tile_size=256, overlap=64`（`9` 个二维高斯加权切片无缝融合）+ `MobileNetV3-UNet ONNX` 推理，单景水体分割精度达 **`Water IoU = 92.95%`**、**`F1 = 96.34%`**，自动滤除 `14` 个微小噪声碎斑并提取出 **`16`** 个带地理坐标的洪涝水体多边形，WGS84 椭球测地总水体面积 **`7.75 km²`**（岸线总周长 `48.06 km`）。

---

## 四、快速开始

### 1. 安装

```bash
pip install -e .
# 如需本地执行 ONNX 导出与 INT8 量化：
pip install -e ".[dev,export]"
```

### 2. 免外部数据集 5 秒一键体验（合成 C 波段双极化弯曲河道洪涝场）

无需下载任何外部遥感数据集，3 秒内直接验证 `4.4` 视乘性 Gamma 相干斑生成、$\sigma^0$ 线性/dB 定标、Lee / Frost / Refined Lee 滤波 `ENL` 与 `EPI` 评估、TorchScript / ONNX 数值对齐、二维高斯无缝滑窗推理、`CRS/Affine` 继承核验及 `GeoJSON` $\text{km}^2$ 面积矢量化：

```bash
python demo.py
```

### 3. 对大幅面双极化 Sentinel-1 GeoTIFF 执行流式分割与矢量化（CLI）

```bash
sar-infer predict \
  --input /path/to/sentinel1_vv_vh.tif \
  --weights weights/mobilenetv3_unet_fp32.onnx \
  --output-mask outputs/water_mask.tif \
  --output-geojson outputs/flood_polygons.geojson \
  --output-summary outputs/summary.json \
  --tile-size 256 \
  --overlap 64 \
  --window-type gaussian \
  --speckle-filter refined_lee \
  --min-area-km2 0.001
```

> 若未指定 `--weights`，`sar-infer predict` 支持基于经相干斑抑制后的双极化 $\sigma^0_{\text{dB}}$ 自动 Otsu 辐射阈值分割回退模式。

### 4. 运行全套单元测试（25 项：物理定标、ENL/EPI 单调性、无缝滑窗、CRS 仿射一致性、ONNX 数值对齐）

```bash
python -B -m unittest discover -s tests -v
```

### 5. 复现公开集训练、ONNX 量化基准与 300 DPI 四联成果图

```bash
# 端到端拉取 Sen1Floods11 公开集、训练双骨干并导出评测 ONNX FP32/FP16/INT8 帕累托表
python scripts/colab_train_and_benchmark.py --data-dir data/sen1floods11 --epochs 40

# 重新渲染 300 DPI 四联成果图（若本地无缓存切片，自动按需流式读取单景公开测试切片）
python scripts/render_showcase_figure.py --output assets/sentinel1_sar_pipeline_showcase.png
```

---

## 五、目录结构

```text
sar-large-infer/
├── src/sar_infer/
│   ├── physics/         # σ⁰ 线性/dB 安全转换、入射角 θ 余弦校正、双极化特征与 Lee/Frost/Refined-Lee 滤波及 ENL/EPI
│   ├── geotiff/         # 2D 高斯/汉宁重叠权重、rasterio 分窗流式滑窗推理（严格继承 CRS/Affine）与椭球面积 km² GeoJSON 矢量化
│   ├── models/          # 标准 ResNet34-UNet (24.44M) 与星上轻量化 MobileNetV3-UNet (1.82M) 及掩膜 CE+SoftDice 损失
│   ├── deploy/          # TorchScript / ONNX 导出、FP16 / INT8 动态与静态 QDQ 量化及多后端推理对齐引擎
│   └── cli.py           # `sar-infer predict` 命令行工具
├── scripts/             # Sen1Floods11 云端实训与 ONNX 帕累托评测脚本、300 DPI 四联成果图渲染脚本
├── benchmarks/          # 实测训练历史 JSON、ONNX FP32/FP16/INT8 帕累托指标 JSON 与真实测试景洪涝矢量 GeoJSON
├── weights/             # 预训练轻量化权重存放目录（二进制权重已通过 .gitignore 排除版本追踪）
├── assets/              # 300 DPI 真实 Sentinel-1 四联成果展示图
├── tests/               # 25 项物理公式、滤波单调性、滑窗无缝性、空间参考一致性与 ONNX 对齐单元测试
└── demo.py              # 免外部大数据 <5 秒端到端一键演示脚本
```

## 六、开源许可

本项目采用 [MIT License](LICENSE) 开源。`Sen1Floods11` 公开基准数据集版权归原始发布方（Cloud to Street / Bonafilia et al., CVPR Workshops 2020）所有。
