# Full与标准ConvNeXt：配对帧数敏感性补充实验

准备日期：2026-10-03。**当前状态：代码及本地核验完成；服务器实验尚未启动。** 本轮SSH返回`Could not resolve hostname 1.tcp.nas.cpolar.cn`，发生在连接和认证前；不能据此判断密码错误或服务器本身故障。

## 在Mac终端一条命令上传并启动

```bash
FIGURE5_GPU=0 bash "/Users/hhh/Documents/Codex/2026-09-21/5-6-sci-normal-simple-chd/outputs/figure5_convnext_comparison_20261003/upload_and_start_from_mac.sh"
```

若Mac终端的SSH可以连接，它会通过端口11301上传独立压缩包、校验SHA256、解压到新的日期目录，然后后台启动。无需重训。默认GPU0用于标准ConvNeXt三种子的推断，后续统计在CPU进行。改用GPU2可设置`FIGURE5_GPU=2`。

打印`LAUNCHED_PID`只表示启动；必须看到最终`COMPLETE.json`才能判定实验完成。

## 使用的既有数据

- Figure4源码：`/home/guozhong/mydirectory/USFM-master/heart_v18_4_figure4_suite_20260925_235249`
- 冻结模型：`/home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_figure4_20260925_235249`
- Full逐帧缓存：`/home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_figure5_steps123_20261002_221026`
- 原Figure5抽帧：已把本地保存的`nested_frame_selections_private.npz`复制并固定为本包的`fixed_frame_selections_private.npz`，运行时要求逐项一致，不只是声称随机种子相同。

## 自动执行内容

1. 核验Figure4协议、源码、模型、患者预测和测试图像哈希。
2. 加载`convnext_baseline`的42、123、2026三个冻结`best.pt`，按原预处理、batch和autocast设置导出逐帧概率。
3. 标准ConvNeXt没有层级头、融合权重均为0。缓存中的hierarchical字段仅为兼容旧导出结构的直接概率副本，不代表增加了模型分支。
4. 按原患者平均方式聚合，核对369名患者、类别132/111/126、原始患者概率、预测、混淆矩阵和指标。三种子必须全部复现通过。
5. Full和基线都使用原100轮嵌套子集，预算1/2/4/8/16/all；主分析保留全部369人，补充分析固定为原365名至少有16帧者。
6. 5000次患者分层配对bootstrap，同一次患者抽样用于两种方法、三个种子、全部轮次和预算。区间是逐项探索性区间，条件于已训练模型、观察到的类别数量及固定抽帧。
7. 输出两模型曲线、同预算Full减基线差值，以及帧数减少效应之差：`(Full_k-Full_all)-(Baseline_k-Baseline_all)`。
8. 生成PNG/PDF/SVG图及包含真实图像附件的Jupyter notebook。不会生成虚构的标准ConvNeXt曲线。

## 结果与日志按日期命名

```text
/home/guozhong/mydirectory/USFM-master/logs/
  heart_v18_4_figure5_full_vs_convnext_YYYYMMDD_HHMMSS_gpu0.log

/home/guozhong/mydirectory/USFM-master/checkpoints/
  heart_v18_4_figure5_convnext_frames_YYYYMMDD_HHMMSS/
  heart_v18_4_figure5_full_vs_convnext_YYYYMMDD_HHMMSS/
```

最终结果目录包含：

- `COMPLETE.json`：完成及复现检查标记。
- `Figure5_Full_vs_ConvNeXt.ipynb`：便携结果notebook，实际图像已嵌入；表格读取单元可手动运行。
- `Figure5_paired_main_369.png/pdf/svg`：六面板主比较。
- `Figure5_paired_strict_16.png/pdf/svg`：固定365人补充比较。
- `main_369_summary.csv`、`main_369_contrasts.csv`：主要指标和配对差值。
- `*_by_seed_repeat.csv`：每种子、每轮、每预算指标。
- `frame_budget_coverage.csv`：预算覆盖及实际帧数。
- `analysis_plan.json`与seal：本次补充分析规则。
- `*_private.npz`：患者级复现与抽样材料，保留在研究受控目录。

## 失败与续跑

- 推断中断：用同一个日期运行已上传的`run_server.sh`，已完成种子会先核验后跳过，未完成种子重新导出。
- CPU分析中断留下结果目录：脚本不会覆盖该目录。可手动执行`run_comparison.py`，保留原`--baseline-cache`，为`--out`指定新的独立日期目录。
- 哈希、类别、患者或概率复现失败：停止分析并查明差异，不放宽阈值换取通过。

## 本地已完成的核验

- 4项数值测试：相同方法的配对差值为0；bootstrap与显式患者重采样一致；基线仅使用直接概率且抽样无重复；差中差计算正确。
- 真实Full缓存审计通过，并复现原100轮选择和六个F1点：0.792943、0.833257、0.859304、0.878248、0.892337、0.903318。
- shell语法和Python语法检查通过。
- 尚未验证服务器上的新基线导出和整套真实比较。`local_validation.json`明确标记该状态。

## 如何解释

帧数较少时相对自身全帧下降更小，不必然意味着绝对性能更高，要同时看绝对曲线和两种配对差值。不要挑某一个有利预算改为主结论，也不要把不显著写成等效。此实验是对现有模型的补充评价，不会自动产生一个新的架构创新。
