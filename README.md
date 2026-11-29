# DriftGuard 企业赛：客观评分对齐早期 QDA 版

2026-11-29 第九轮独立源码分支。最新变化是把通过严格门槛的 A 甲苯 QDA 候选从末轮提前到首个完整候选，并压缩 PyTRiO Sampler 决策上下文；B/C 保持已验证模型。完整证据和边界见 [PHASE9_RELEASE_REPORT.txt](PHASE9_RELEASE_REPORT.txt)。

固定公开验证：A Accuracy 0.9670418006、Macro-F1 0.9226976172；B RMSE 537.3277788845、MAE 428.6318198883；C RMSE 47.6150484117、MAE 33.4570065835。以上不是平台隐藏或正式成绩。镜像内真实 PyTRiO 十轮使用 924 Token，较上一 Linux 真实回放 3,080 Token 下降 70.0%。

本分支新增 `objective_score.py`，严格实现公开客观分公式，但不猜测平台未公开的冻结阶段、基线、参考值和漂移事件。增量镜像使用 `Dockerfile.score_aligned`，要求先有本地基底 `driftguard-a-qda-c-cache:20261129-trial`。

---

2026-11-29 独立源码发布。A 气体分类、B 轴承 RUL、C 发动机 RUL 使用 CPU 续训，PyTRiO Sampler 驱动 Harness 决策。基于本地提交 `c8a9ac043b138882d71012a139302329a9648bb4` 的源码快照，新仓库不携带旧仓库 Git 历史。

## 本轮结果与范围

同一赛事授权固定公开验证集；不是平台隐藏或正式成绩。A/B 新候选未通过门槛，保持原模型。C 为小幅提升，未达到大幅改善目标。

| 指标 | 原确认版本 | 新 Linux 守门版 |
|---|---:|---:|
| A 准确率 / Macro-F1，1244 条 | 0.9662379421 / 0.8926785378 | 保持 |
| B RMSE / MAE，1679 条，分钟 | 537.3277788845 / 428.6318198883 | 保持 |
| C RMSE，23049 条，循环 | 47.7744148880 | 47.6150484117 |
| C MAE，循环 | 33.5498323054 | 33.4570065835 |
| C NASA 总评分 | 2310159540.559453 | 2211490656.205891 |
| C 真实 RUL<50 的 RMSE | 20.4734515440 | 20.4437742711 |
| C 同切片正高估 P95 | 56.2494867217 | 56.2247920924 |

NASA 总评分下降约 4.27%；冷预测 CPU 增加约 2.3%–4.7%，不是资源效率改善。训练侧设备留出在历史开发中重复使用，不视为全新设备总体的无偏评估。没有新增平台隐藏或正式评测。

C 在训练侧拟合条件白化和健康特征，工况 10、20 使用新读出，其余保留完整旧读出。候选须通过同轮旧读出配对风险检查；不合格或训练超时则保留已完成旧候选，仍需宿主与 Sampler 批准。

完整方法、消融拒绝原因、指标切片与命令见 [PHASE7_RELEASE_REPORT.txt](PHASE7_RELEASE_REPORT.txt) 和 [release/paired_results.json](release/paired_results.json)。旧版说明保存在 `docs/README_20261127.md`，其中旧镜像、旧 Sampler 和旧结果均属历史资料。

## PyTRiO 与 SwanLab

使用已有完成微调的持久化 Sampler：

```text
trio://run_z91ft6qqutj6/sampler_weights/tri-c-20261127T140954-ceb4d8-sampler
```

- [对应已有 12 步 SFT 训练记录](https://swanlab.cn/@25165030/zhixun-school_from_813_1794808892434/runs/8p8bstr2)
- [本轮 Linux 守门版真实 Sampler 十轮回放](https://swanlab.cn/@25165030/zhixun-school_from_813_1794808892434/runs/zf6hzi3y)：10/10 完成，3524 输入 + 110 输出 Token。
- 本轮新增 CPU 工业训练，未新增 Sampler SFT，保持 Sampler 固定以区分工业模型收益。25 条训练、对照和审计记录已全部云端读回；见 `release/swanlab_verified_runs.json`。

API Key 不随源码分发。在评测平台填写本人有权调用上述权重的密钥。

## 运行与镜像

Python 3.11–3.12；Contest Harness SDK 1.0.2。按 `requirements.txt` 安装依赖；PyTRiO 依赖见 `requirements-pytrio.txt`。本地项目使用 `.venv/Scripts/python.exe`。

```powershell
.venv/Scripts/python.exe -B -X utf8 -m unittest discover -s tests
```

`scripts/run_c_health_route.py` 会执行实际研究训练，没有 `--help` 解析；完整复现命令与必须恢复的注册参考工件见本轮报告。

最终本地测试 228 项通过；Linux 镜像对 25972 条公开样本完成预测一致性验证。部分测试/实验需要恢复赛事授权数据、原始训练/验证划分和注册的参考工件；仓库不包含数据、工业检查点、完整本地日志或容器 TAR。不能声称空仓克隆后可独立重跑完整实验。

已验证独立试运行镜像：`driftguard-c-health-route:20261129-guarded`。

```text
TAR: DriftGuard_C_health_route_guarded_linux-amd64.tar
SHA256: 4032b7782907b00a4a62f2f3c3de222a1cf2395314f3179a8ea7d07d7e2f1372
Docker image: sha256:09f2fe635a92272dd7ee4b67acfeab9f79cf8d706e9fe07356ab127485815e4c
```

TAR 独立提供，在评测平台上传后使用平台返回的镜像条目 ID。它与本机 Docker image ID 不同。

本轮增量构建文件为 `Dockerfile.c_health_guarded`，要求先有本地基底 `driftguard-predict-efficiency:20261128`：

```sh
docker build --platform linux/amd64 -f Dockerfile.c_health_guarded -t driftguard-c-health-route:source .
```

重建不承诺字节相同，已验证 TAR 及 SHA256 为交付依据。根目录其他 Dockerfile 属历史配置，不能替代本轮构建文件。

来源、随包参考实现和辅助编程披露见 [NOTICE.md](NOTICE.md)。赛事数据及参考资料使用范围以主办方与原发布者许可为准。
