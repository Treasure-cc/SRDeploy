# ESRGAN-PSNR ×4 生成器导出与 CPU 精度校验

在仓库根目录使用 Python 3.12 和 Linux 本地文件系统。以下命令将权重和模型保存在已忽略的 models 目录。每次运行请选择新的输出文件名。

```bash
python3.12 -m venv build-venv
source build-venv/bin/activate
python -m pip install torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy onnx==1.17.0 onnxruntime==1.20.1
mkdir -p models
test -e models/esrgan.pth || curl -fL https://download.openmmlab.com/mmediting/restorers/esrgan/esrgan_psnr_x4c64b23g32_1x16_1000k_div2k_20200420-bf5c993c.pth -o models/esrgan.pth
python export_esrgan.py models/esrgan.pth models/esrgan.onnx
python -m unittest -v test_verify_ort integration_ort_cli
```

模型配置来自 MMagic 1.2.0 的 esrgan_psnr-x4c64b23g32_1xb16-1000k_div2k。脚本只接受上方权重，核对完整 SHA-256 后严格加载 23 个 RRDB 和两级 ×2 上采样层。使用 PyTorch 导出 opset 17，固定批量 1 和通道 3，高宽动态。输入采用 RGB、NCHW、FP32，像素值归一化至 [0,1]。输出为未裁剪的浮点张量。

校验使用固定种子的随机输入和同一生成器的 PyTorch 输出。三组输入高宽分别为 8×13、17×11 和 32×32。每个元素的绝对误差须小于等于 1e-4 + 1e-4 × 参考值绝对值。每行 JSON 对应一组输入。全部通过后，脚本通过同一文件系统的硬链接发布模型，已有文件会受到保护。

此步骤验证 PyTorch 与 ONNX Runtime 的数值一致性。它不评估自然图像重建质量，也不生成 MMDeploy SDK 所需的配置文件。后续接入 Restorer 时须另外验证预处理、后处理和 SDK 模型包。
