# QB-CARefine-Agglo

可复现的 QB-CARefine-Agglo 主体实验代码。该目录只包含代码、配置和运行说明，不包含原始 tractogram、TRK 文件、逐被试大体量结果或任何访问凭据。

## 主体实验

主体实验在 81 名 common_test 被试上比较：

- QuickBundles-8 mm
- QuickBundles-10 mm
- MiniBatchKMeans（K=40）
- RecoBundles
- QB-CARefine-Agglo（K=40）

输入顺序由随机种子 1110 固定打乱。QuickBundles 和本文方法均使用32点重采样流线；QuickBundles初始聚类内部使用 MDF_12points。

## 主要参数

```text
K = 40
resample_points = 32
qb_threshold = 8.0 mm
qb_mdf_points = 12
hard_ratio = 0.20
neighbor_count = 3
local_cluster_ratio = 0.60
boundary_confidence_threshold = 0.20
representative_scale = 2.0
representative_min = 5
representative_max = 50
representative_candidate_max = 2000
IDK psi = 50
IDK iterations = 50
boundary MDF/IDK weights = 0.5 / 0.5
global MDF/endpoint/direction/length weights = 0.50 / 0.25 / 0.15 / 0.10
random_state = 1110
```

## 软件环境

依赖版本见 `requirements.txt`。主体实验使用 Python 3.10，NumPy 2.2.5、SciPy 1.15.3、scikit-learn 1.7.2、DIPY 1.11.0，并使用 nibabel、pandas 和 psutil。实验服务器为 Linux x86_64，CPU-only；OpenMP/MKL 后端线程限制为1，并行度由入口参数控制。

## 运行

```bash
python test.py --dry-run
python test.py --run --workers 10 --data-root /data/hxl/full_brain_83
python test.py --run --methods carefine --subjects sub-1129
```

也可以通过环境变量设置数据和结果目录：

```bash
QBCARE_DATA_ROOT=/path/to/full_brain_83
QBCARE_RESULT_ROOT=/path/to/output
```

核心算法实现位于 `source/core/reference/run_subject_1148_qb_hardidk_agglo.py`，批量运行入口位于 `source/core/run_qb_hardidk_agglo.py`。本目录未包含原始数据；运行者需要自行准备具有相同目录结构的数据集。
