# 3DGS_REAL2SIM

## M3 · 会议室实拍与玻璃优化版高斯渲染

[查看右、中、左三个机位的并排对照与像素误差](docs/M3.md)

## M2 · 看清纸盒条码

同一组留出机位，平均 PSNR 从 28.87 提高到 35.42 dB。下排放大了同一个标签，依次为仿真真值、原模型、新版和新版误差。

![训练结果与真值逐像素对照](docs/media/surface-comparison.png)

[图文与复现](docs/M1-M2.md) · [新版环绕视频](docs/media/surface-orbit.mp4)

## 自己训练一次 3DGS · 纸盒重建

从同一批 350 个高斯出发，用 Blender 采集的 35 张图训练，预留连续 5 个视角测试。增密组最终达到 1,600 个高斯，测试视角平均 PSNR 从固定数量组的 25.65 dB 提高到 28.87 dB。下图播放的是同一个留出机位的训练过程。

![留出视角上的 3DGS 训练过程](docs/media/training.gif)

[图文实验报告 · 从 P1 的一个像素到仿真纸盒训练](docs/M1-M2.md) · [训练视频](docs/media/training.mp4) · [原版模型 360° 环绕对照](docs/media/orbit.mp4) · [里程碑](ROADMAP.md)

## 资料

- [其域 P1 官方手册：LCC 和 PLY 导出](https://docs.xgrids.com/en-us/01-portalcam-p/01-portalcam-p1/latest/05-faq.html)
- [3D Gaussian Splatting 原论文](https://doi.org/10.1145/3592433)
- [Wu 等人的 4D Gaussian Splatting 论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_4D_Gaussian_Splatting_for_Real-Time_Dynamic_Scene_Rendering_CVPR_2024_paper.pdf)

## 实验 01 · 改变高斯形状后，会议室里哪里变化最大？

已用「会议室2」裁剪版的 879,753 个高斯完成一次固定机位对照。保持每个高斯的中心、颜色和峰值不透明度，分别用原始三轴和等体积球形重渲染；球的半径参数为三个轴长参数的几何平均。桌面的外轮廓仍然可辨，远处白板和墙面则出现大片斑点。拉长的高斯可以沿表面铺开；球化会改变相邻高斯在画面上的覆盖和重叠。

在 960 × 600 个像素中，311,379 个像素的 RGB 三通道平均绝对差超过 10（8 位色值），全图平均绝对差为 25.49。本实验衡量两种形状的画面差异；真实照片重建误差尚待独立机位验证。

在本机仓库根目录运行以下命令可重建三联图、桌沿裁剪和指标。脚本使用 NumPy、Numba 和 Pillow，在 CPU 上执行。输入采用该会议室裁剪版的 14 个 float 字段布局、零阶球谐颜色和以 Z 轴向上的坐标约定。

```bash
python experiments/01_shape/render.py \
  ../Real2Sim-GPT6/experiments/meeting_room_newton/assets/Room_3DGS.ply \
  experiments/01_shape/local_results
```

生成的 comparison.jpg 从左到右为原始形状、等体积球形、放大四倍的逐通道绝对差。table_edge.png 为同一区域的原分辨率裁剪。场景文件和室内图像保存在本机。
