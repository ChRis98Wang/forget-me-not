# QYRO Q1 V3 模型核验

ScaleBFM Q1 和 FRAX Q1 都使用 QyroTech（原 PrimebotTech）公开的 Q1 V3 机器人描述，固定提交为 `9657817ba375f41b0e5d2b62d8d6b72b757cdf4f`。源 MJCF 与 URDF 根节点都命名为 `q1_v3`。同提交 ROS `package.xml` 仍使用旧包名 `Q1-V2.0-URDF-0601` 和包版本 `1.0.0`，请以固定提交及文件路径识别模型。[ScaleBFM Q1](https://github.com/ChRis98Wang/scalebfm-loco/blob/c15011e9154f70be5af5d2c5efbcdeaca8de64e1/q1/README.md) · [厂商 MJCF](https://github.com/QyroTech/qyro-q1-urdf/blob/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/xml/q1_v3.xml) · [厂商 URDF](https://github.com/QyroTech/qyro-q1-urdf/blob/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/urdf/q1_v3.urdf) · [ROS 包清单](https://github.com/QyroTech/qyro-q1-urdf/blob/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/package.xml)

厂商 `package.xml` 声明 `BSD`。该提交的公开文件树缺少完整条款与版权声明，具体 BSD 版本及资产再分发范围尚未核实。FRAX Q1 的 MIT 许可适用于适配器代码。运行时使用显式路径读取外部模型，厂商 XML、URDF、STL 以及派生 XML 保存在交付代码树以外。[厂商固定提交文件树](https://github.com/QyroTech/qyro-q1-urdf/tree/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f) · [FRAX 第三方资产声明](https://github.com/ChRis98Wang/frax-q1/blob/main/THIRD_PARTY_NOTICES.md)

## 获取并加载

从厂商固定提交获取 `xml/q1_v3.xml`，把文件保存在本机自己的模型目录。示例使用仓库之外的目录，其路径可按本机设置修改。`prepare.py` 只读取显式外部输入，库函数可直接将源 XML 转为内存中的 mesh-free XML。[固定提交原始文件](https://raw.githubusercontent.com/QyroTech/qyro-q1-urdf/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/xml/q1_v3.xml)

```bash
mkdir -p "$HOME/.local/share/qyro-q1-v3"
q1_model_dir="$HOME/.local/share/qyro-q1-v3"
curl -fL --max-filesize 100000 \
  https://raw.githubusercontent.com/QyroTech/qyro-q1-urdf/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/xml/q1_v3.xml \
  -o "$q1_model_dir/q1_v3.xml"
sha256sum "$q1_model_dir/q1_v3.xml"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m q1_core.prepare \
  --source "$q1_model_dir/q1_v3.xml" --out "$q1_model_dir/q1_mesh_free.xml"
```

- 源 MJCF SHA-256 为 `f427baa7c37905358ad86499a3df654c7676eec5658c2d3da356863bcde571cc`。
- 派生无网格 MJCF SHA-256 为 `4dbedd98663a2e044492721d70a5b460e4c1a0978cb9fb4bd4509189298176cf`。转换与公开 ScaleBFM Q1 的几何及输出字节一致。[ScaleBFM prepare_model.py](https://github.com/ChRis98Wang/scalebfm-loco/blob/c15011e9154f70be5af5d2c5efbcdeaca8de64e1/q1/prepare_model.py)
- `load_model(path)` 接受以上任一文件。MuJoCo 可通过 `mujoco.MjModel.from_xml_string(load_model(path).decode("utf-8"))` 加载。

## CPU 实测

MuJoCo 3.8.0 在 CPU 中加载两种输入均成功。100 个被动步共计 0.200 s，末帧两个接触和有限状态。编译后 `nq=29`、`nv=28`、`nu=0`、`njnt=23`、`nbody=27`（含世界）、`ngeom=46`、`nmesh=0`、`nsite=1`、`nsensor=0`、`ncam=0`。初始 pelvis 高度 0.48 m，模型质量 16.917288 kg，pelvis 质量 1.82817 kg。独立解析 URDF 得 22 个 revolute、3 个 fixed，显式惯性质量总和 16.917298 kg。

关节沿 MuJoCo 编译顺序排列，名称统一追加 `_joint`。`floating_base_joint` 占 qpos `0:7`、qvel `0:6`，四元数为 WXYZ。

| 顺序 | 关节 | 角限位 rad | XML 最大力矩幅值 N·m |
| --- | --- | --- | --- |
| 左腿 6 | `left_hip_pitch`, `left_hip_roll`, `left_hip_yaw`, `left_knee`, `left_ankle_pitch`, `left_ankle_roll` | `[-2.95,1.47]`, `[-0.6,1.47]`, `[-1.47,1.47]`, `[0.1,2.34]`, `[-0.7,0.38]`, `[-0.3,0.3]` | 36, 36, 36, 36, 22, 22 |
| 右腿 6 | `right_hip_pitch`, `right_hip_roll`, `right_hip_yaw`, `right_knee`, `right_ankle_pitch`, `right_ankle_roll` | `[-2.95,1.47]`, `[-1.47,0.6]`, `[-1.47,1.47]`, `[0.1,2.34]`, `[-0.7,0.38]`, `[-0.3,0.3]` | 36, 36, 36, 36, 22, 22 |
| 腰 2 | `waist_roll`, `waist_yaw` | `[-0.22,0.22]`, `[-1.47,1.47]` | 36, 36 |
| 左臂 4 | `left_shoulder_pitch`, `left_shoulder_roll`, `left_shoulder_yaw`, `left_elbow` | `[-3.04,1.47]`, `[0,1.54]`, `[-1.47,1.47]`, `[-0.8,1.57]` | 22, 22, 22, 22 |
| 右臂 4 | `right_shoulder_pitch`, `right_shoulder_roll`, `right_shoulder_yaw`, `right_elbow` | `[-3.04,1.47]`, `[-1.54,0]`, `[-1.47,1.47]`, `[-0.8,1.57]` | 22, 22, 22, 22 |

力矩列为 XML 的 `actuatorfrcrange`，模型未定义执行器。向 `qfrc_applied` 注入力矩的环境须自行裁剪。[厂商 MJCF](https://github.com/QyroTech/qyro-q1-urdf/blob/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/xml/q1_v3.xml) · [ScaleBFM CPU 仿真](https://github.com/ChRis98Wang/scalebfm-loco/blob/c15011e9154f70be5af5d2c5efbcdeaca8de64e1/q1/sim.py)

## 脚底接触与支撑几何

源 MJCF 在左右 `ankle_roll_link` 和 `head_link` 使用三个有碰撞的 STL geom。转换保留 31 个柱体、4 个盒体和地面，省去所有视觉网格和头部碰撞，每脚使用 5 个半径 2 mm 的球。踝局部四球中心为 `x=-0.050 / 0.095 m`、`y=±0.023 m`、`z=-0.0391 m`，第五球位于 `(0.120, 0.000, -0.035) m`。地面名为 `floor`，z=0，摩擦系数为 0.6，`condim=3`，`priority=1`。[ScaleBFM 转换](https://github.com/ChRis98Wang/scalebfm-loco/blob/c15011e9154f70be5af5d2c5efbcdeaca8de64e1/q1/prepare_model.py)

单独测量厂商固定提交的左右踝 STL。原始 MJCF 的脚碰撞没有额外 geom 变换和缩放，原始 STL 顶点可直接视为踝局部坐标。毫米尺寸如下，两脚结果在所列精度下一致。[左踝 STL](https://github.com/QyroTech/qyro-q1-urdf/blob/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/meshes/left_ankle_roll_link.STL) · [右踝 STL](https://github.com/QyroTech/qyro-q1-urdf/blob/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/meshes/right_ankle_roll_link.STL)

| 范围 | X mm | Y mm | Z mm |
| --- | --- | --- | --- |
| 全网格包围盒 | `[-57.760,115.434]` | `[-32.935,32.935]` | `[-39.944,25.685]` |
| 最低点上方 0.1 mm 的顶点凸包 | `[-54.599,96.376]` | `[-31.630,31.626]` | `[-39.944,-39.844]` |
| 最低点上方 0.5 mm 的顶点凸包 | `[-56.443,100.611]` | `[-32.577,32.570]` | `[-39.944,-39.444]` |

0.1 mm 薄层在 XY 平面上的凸包有 41 个顶点，面积为 9,133.84 mm²。逐次去掉形成最小三角面积的顶点，可得下述内接八边形。米制坐标须各除以 1000。该八边形描述近似平足几何，加载后的五球模型具有自己的接触点和力。

```text
(94.907, 24.442), (63.939, 31.476), (-38.975, 30.323),
(-53.843, 16.948), (-53.840, -16.956), (-38.965, -30.326),
(63.982, -31.451), (95.638, -23.684)
```

复测时，将上述两个固定提交的踝 STL 保存在外部模型目录。左右文件各为 1,341,584 字节。左 SHA-256 为 `3a4c01dfa708f45bb925485040bbb2a286fb74ecfce03d5635b2c5701e35ab04`，右 SHA-256 为 `072c4b056fee37f778e1c018bf883a98caf49cbb543738275e4d2ccd34635506`。下面的 CPU 代码分别读取二进制 STL 的顶点。调用时将两个 STL 路径传给 `python -`。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python - \
  "$q1_model_dir/left_ankle_roll_link.STL" \
  "$q1_model_dir/right_ankle_roll_link.STL" <<'PY'
from pathlib import Path
from sys import argv

import numpy as np
from scipy.spatial import ConvexHull

triangle = np.dtype([("floats", "<f4", (12,)), ("attributes", "<u2")])
for path in map(Path, argv[1:]):
    data = path.read_bytes()
    facets = np.frombuffer(data, dtype=triangle, offset=84)
    assert len(facets) == int.from_bytes(data[80:84], "little")
    vertices = np.unique(facets["floats"][:, 3:].reshape(-1, 3), axis=0) * 1000
    print(path.name, vertices.min(axis=0), vertices.max(axis=0))
    for thickness in (0.1, 0.5):
        points = vertices[vertices[:, 2] <= vertices[:, 2].min() + thickness, :2]
        hull = ConvexHull(points)
        print(thickness, points.min(axis=0), points.max(axis=0), hull.volume)
        if thickness == 0.1:
            boundary = points[hull.vertices]
            while len(boundary) > 8:
                previous = np.roll(boundary, 1, axis=0) - boundary
                following = np.roll(boundary, -1, axis=0) - boundary
                areas = np.abs(previous[:, 0] * following[:, 1] - previous[:, 1] * following[:, 0])
                boundary = np.delete(boundary, np.argmin(areas), axis=0)
            print(np.round(boundary, 3))
PY
```

厂商同提交 `q1_v3_with_points.urdf` 在脚网格之外为每脚显式定义半径 4 mm 的四个球，踝局部球心 `x=-0.05 / 0.095 m`、`y=±0.022 m`、`z=-0.040 m`。这是另一组有来源的四点几何，脚尖抬起时的点接触由模型选择决定。[厂商带触地点 URDF](https://github.com/QyroTech/qyro-q1-urdf/blob/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/urdf/q1_v3_with_points.urdf)

## ToF 与产品规格

量产 Q1 标准版和探索版的官方参数为 88 cm、约 16 kg 含电池、22 个自由度，摄像头栏为单目。Q1 Pro Expert 的参数为 88 cm、约 17 kg 含电池、22 个自由度，列表包含两枚鱼眼摄像头和 ToF 摄像头。官方规格表未给 ToF 的位置、朝向、视场角、测距范围、分辨率和刷新频率，厂商 Q1 V3 MJCF 只有 pelvis 上的 `imu_0` site。V3 仿真质量与 Pro Expert 的标称重量接近，但公开模型未指定硬件 SKU。模拟 ToF 的几何和噪声参数属于仿真假设。[Q1 标准及探索版规格](https://www.qyro.com/product_spec4.html) · [Q1 Pro Expert 规格](https://www.qyro.com/product_spec13.html) · [Q1 V3 MJCF](https://github.com/QyroTech/qyro-q1-urdf/blob/9657817ba375f41b0e5d2b62d8d6b72b757cdf4f/xml/q1_v3.xml)
