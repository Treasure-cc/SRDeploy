# ESRGAN-PSNR ×4 的 MMDeploy CPU 验证

从仓库根目录操作。先按 [导出说明](ESRGAN_EXPORT.md) 生成 `models/esrgan.onnx`。使用 Linux x86-64、Python 3.12、C++17 和 CMake 3.20 或更新版本。以下命令采用官方 1.3.1 CPU 发行包，建议在空的构建目录和独立 Python 环境中运行。

```bash
set -e
python -m pip install numpy==1.26.4 onnx==1.17.0 onnxruntime==1.20.1
python package_esrgan.py models/esrgan.onnx models/sdk
mkdir -p build-sdk
curl -fL https://github.com/open-mmlab/mmdeploy/releases/download/v1.3.1/mmdeploy-1.3.1-linux-x86_64.tar.gz -o build-sdk/sdk.tgz
echo '1a03bda2b419c71282e1de937f3e84fd0760c1703dc03aa423f77706b02d4e16  build-sdk/sdk.tgz' | sha256sum -c -
tar xzf build-sdk/sdk.tgz -C build-sdk
export MMDEPLOY_ROOT="$PWD/build-sdk/mmdeploy-1.3.1-linux-x86_64"
export LD_LIBRARY_PATH="$MMDEPLOY_ROOT/lib:$MMDEPLOY_ROOT/thirdparty/onnxruntime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DSR_SDK_TEST=ON -DSR_MOCK_TESTS=ON \
  -DSR_MMDEPLOY_INCLUDE="$MMDEPLOY_ROOT/include" \
  -DSR_MMDEPLOY_LIBRARY="$MMDEPLOY_ROOT/lib/libmmdeploy.so" -DSR_MODEL_DIR="$PWD/models/sdk"
cmake --build build-cpu -j4
ctest --test-dir build-cpu --output-on-failure
python verify_sdk_ort.py ./build-cpu/sdk_smoke models/sdk models/esrgan.onnx
```

## 如何读结果

- 打包程序检查单文件图、lr 和 sr 名称、ONNX 结构与两帧参考输出。它只面向本项目导出的 RGB FP32 生成器。指定新目录，已有目录会被拒绝。模型目录下的 end2end.onnx、deploy.json 和 pipeline.json 只保留在本地。
- Transform 把 BGR8 转成归一化的 RGB 张量。Net 将 img 映射到 lr，将 sr 暴露为 output。TensorToImg 把三通道结果转成 RGB8。C++ 适配器复制 SDK 的缓冲区，在副本中交换红蓝通道，保持对外 BGR8 接口。已标记为 BGR 的结果直接复制。
- CTest 的 sdk_x4_cpu 检查输出尺寸及两次推理的差异。最后一条命令另用 Python ORT 生成参考帧，逐通道检查 32×24 到 128×96 的两组输入。两帧 over_1 均应为 0，允许取整相差一级。该过程只比较量化后输出，不能据此推断自然图像 PSNR 或 GPU 性能。
- 找不到后端时，检查 LD_LIBRARY_PATH 是否包含发行包的 lib 和 thirdparty/onnxruntime/lib。SDK 插件使用包内的 ORT 1.15.1，Python 参考进程使用 ORT 1.20.1。

## 2027-01-02 分块接缝回归

完成上面的 CPU 配置后，在相同终端执行。此项仅适用于本项目动态尺寸的 ESRGAN-PSNR ×4，默认关闭，避免影响其他模型。

```bash
cmake -S . -B build-cpu -DSR_ESRGAN_TILE_TEST=ON
cmake --build build-cpu -j4
ctest --test-dir build-cpu -R '^sdk_tile_cpu$' -V
```

固定 35×29 合成 BGR8 输入，整图推理得到 140×116 参考图。以 20×20 低分辨率像素为核心切四块，右下角核心只有 15×9。每个 halo 都必须调用四次 Restorer。按通道统计整幅 MAE、接缝 MAE 和全图最大绝对差。接缝取输出坐标 x 或 y 在 [76,84) 的区域，交点只计一次。

MMDeploy 1.3.1 CPU 本次测得 halo 为 0、4、8、12、20 时，接缝 MAE 分别为 16.7591、4.62718、1.5121、0.255208、0。测试要求 halo 8 优于无边距，并要求 halo 20 时逐字节一致，因为此时每块都能看到完整输入。最后一项只验证裁剪拼接。更大的边距会增加重复计算，这组数据不能确定生产环境最佳边距或自然图像重建质量。
