# 实验1：主体算法对比

运行五组配置：QuickBundles-8 mm、QuickBundles-10 mm、MiniBatchKMeans
（K=40）、RecoBundles和QB-CARefine-Agglo（K=40）。输入顺序按随机种子1110固定打乱。

```bash
python test.py --dry-run
python test.py --run --workers 10 --data-root /data/hxl/full_brain_83
```

可用 `--methods qb8 qb10 minibatch recobundles carefine` 选择方法，用
`--subjects sub-1001` 做单被试检查。原始逐被试结果写入 `outputs/<方法>/subjects/`，
10000次被试级bootstrap汇总写入 `outputs/summary/`。
