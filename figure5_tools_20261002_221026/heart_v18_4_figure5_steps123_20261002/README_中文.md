# Figure 5 前三步：固定规则、逐帧导出、全帧复现

## 当前完成状态（2026-10-02）

已固定本次分析规则、编写独立导出/复现脚本、验证本地真实患者参考数据、通过8项本地检查（包含人工构造图像的CPU推断集成检查）。**尚未连接服务器成功，未导出真实逐帧概率，未验证真实服务器全帧复现。** 本地模拟检查不是论文结果。

SSH连接仍在域名解析阶段失败；本会话此前DNS测试有Operation not permitted。需在可访问SSH的用户Mac终端运行上传启动脚本。该脚本会实际上传并启动任务，启动成功不等于推断完成。

## 第一步：已固定的分析规则

- Full种子42/123/2026全部纳入；各自评价，不挑最佳种子，不做种子集成。
- 融合权重分别0.1/0.1/0；沿用验证集已选择的权重。
- 原始best.pt、测试患者、原manifest帧顺序和图像、原测试transform、原eval_batch_size、CUDA autocast和FP32概率、原算术平均聚合。
- 同样369名患者，标签人数132/111/126。与Figure3/4完全相同的原始测试NPZ SHA256。
- 本次为后续敏感性分析执行前固定规则；不是研究开始前预注册。内部测试历史已被查看。
- 概率容差绝对1e-5，rtol=0；硬分类必须0差异，混淆矩阵/召回/准确率/F1精确相同；AUC/ECE/Brier允许1e-5数值差。超限不自动放宽。
- 同时验证“先平均分支再融合”（原程序）与“先融合帧再平均”的数值差和argmax一致，避免极近边界时后续帧数分析换聚合顺序造成变化。

`declared_analysis_rules.json`及SHA256记录本地已固定规则。服务器的freeze命令进一步核对实际检查点、源文件、协议、全部原测试图像字节以及患者预测，并写analysis_plan.json与seal。服务器通过前，不声称实际检查点已核验。

## 一条命令：Mac上传并在GPU0启动

在Mac终端运行（不要在服务器运行这条Mac路径命令）：

```bash
bash "/Users/hhh/Documents/Codex/2026-09-21/5-6-sci-normal-simple-chd/outputs/upload_figure5_steps123_20261002.sh"
```

默认GPU0，顺序推断3个种子；使用SSH端口11301，远端USFM环境。密码只在Mac终端输入。若想GPU2，运行前加`FIGURE5_GPU=2`。不会结束其他训练作业；使用者应选择有足够显存的GPU。保持原batch size=4，不为适配OOM静默更改。

该命令执行：上传ZIP→校验上传SHA256→解压至新日期目录→nohup启动run_steps123.sh→打印PID、日志和完成标记路径。过程中没有重新训练、没有W&B上传，也不修改原Figure4套件、检查点、参考预测或图像。所有输出都进入新Figure5目录，Python不会在原源码目录写__pycache__。

默认原代码目录：
`/home/guozhong/mydirectory/USFM-master/heart_v18_4_figure4_suite_20260925_235249`

默认原结果目录：
`/home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_figure4_20260925_235249`

## 服务器执行的顺序

1. freeze：源文件签名、protocol/manifest/frozen/selected Full检查点/预测哈希、完整测试帧字节检查；保存analysis_plan.json、analysis_plan_seal.json、test_frame_manifest.json、patient_frame_counts.csv。
2. export：各seed加载原best.pt，eval+no_grad，禁用训练增强，逐帧导出。每个seed完成立即检查全帧复现；失败停止并留下报告。
3. verify：重新检查3seed输入和缓存哈希、图像完整性以及复现结果；只有全部通过，才写READY_FOR_FRAME_SENSITIVITY.json。

不会运行原evaluate-test命令，不重新选择权重，不触发训练。首次成功导出后，重复调用export会校验已有缓存，不再运行GPU。若导出中断且尚无receipt，再次调用会从该seed开始重新导出；已有receipt但校验失败会停止，不会自动覆盖“修好”。修复原因后可使用新的日期输出目录。

原run_steps123.sh默认从服务器Asia/Shanghai时间生成日期命名。日志例如：
`logs/heart_v18_4_figure5_steps123_YYYYMMDD_HHMMSS_gpu0.log`

结果例如：
`checkpoints/heart_v18_4_figure5_steps123_YYYYMMDD_HHMMSS/`

## 成功时的文件

```
analysis_plan.json
analysis_plan_seal.json
test_frame_manifest.json
patient_frame_counts.csv
stage_status.json
seed_42/
  frame_predictions.npz
  export_receipt.json
  reproduced_patient_predictions.npz
  reproduction_report.json
seed_123/ ...
seed_2026/ ...
READY_FOR_FRAME_SENSITIVITY.json
```

每份frame_predictions.npz包含：
- frame_ids：原manifest相对路径的SHA256，唯一且跨种子一致；
- patient_ids：每帧患者ID；
- frame_y：每帧真实类别（0/1/2）；
- frame_direct_prob：N×3；
- frame_hierarchical_prob：N×3；
- frame_prob：原权重融合的N×3概率。

frame_ids通过test_frame_manifest.json中的path哈希可追溯到原图。患者ID和路径只在受控研究目录保存，不能当作可公开论文附件。

报告给出原/复现指标、最大概率差、超容差项数、argmax差异数。典型通过输出：
`ALL THREE SEEDS PASSED. READY_FOR_FRAME_SENSITIVITY.json created.`

仅有PID或nohup启动信息、单个seed通过，都不代表三步全部完成。READY标记只表示已为下一步帧预算分析准备好；本包没有执行100轮抽帧、亚组分析或生成Figure5结果图。

## 手动执行／恢复

上传脚本会打印实际CODE目录与STAMP。进入该CODE目录，在原USFM环境运行：

```bash
CUDA_VISIBLE_DEVICES=0 bash run_steps123.sh YYYYMMDD_HHMMSS
```

替换为上次真实日期可恢复同一输出；改为新日期会创建新输出。不要直接使用文字YYYYMMDD_HHMMSS。

如果源代码路径实际不同，可设置FIGURE4_SOURCE；结果路径不同可设置FIGURE4_SUITE。但目标实验协议哈希必须与当前Figure3/4一致，否则脚本会拒绝继续。

如需手动分开命令：

```bash
python figure5_steps123.py freeze --source ORIGINAL_CODE --suite FROZEN_SUITE --out NEW_OUTPUT
python figure5_steps123.py export --source ORIGINAL_CODE --suite FROZEN_SUITE --out NEW_OUTPUT --device cuda --seeds 42 123 2026
python figure5_steps123.py verify --source ORIGINAL_CODE --suite FROZEN_SUITE --out NEW_OUTPUT
```

日志出现失败时，优先查看具体错误与seed目录的reproduction_report.json，不应改变容差、删除患者或重选模型以获得通过。

## 本地验证范围

8项检查：真实参考NPZ哈希与患者聚合、原概率复现、错误概率拒绝、标签/ID错位拒绝、非均匀帧数均值及线性融合、帧身份/融合错误拒绝、路径越界拒绝、原子输出/进程锁；其中CPU集成测试使用6张人工图像、3名虚拟患者，验证实际推断导出和缓存复验链路。详见local_test_results.txt。

没有原服务器图像、best.pt和原完整protocol可供本地运行，因此真正的冻结检查和369患者全帧重新推断必须在服务器执行。不得将测试夹具或患者概率伪造为逐帧预测。
