# SRDeploy

Stage 00 · C++17 CPU 测试工程

使用单通道最近邻放大模拟 ×4 推理，验证分块裁剪、像素覆盖、有界队列、流水线和跨线程异常传播。暂未接入 MMDeploy 或真实超分权重。

## 构建和测试

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

也可使用 g++ -std=c++17 -pthread main.cpp -o srdeploy_lab 编译，再执行 ./srdeploy_lab。

下一阶段将接入 MMDeploy Restorer，先用 ONNX Runtime 验证 ESRGAN-PSNR ×4 的输出。
