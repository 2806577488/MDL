# 生成数据未纳入此 Git 仓库

本次 GitHub 上传是精简版：`runs/phase0c/seed-20261220/` 下只包含 `models/` 与 `reports/`；生成的 `data/` 目录（19,736 个文件，约 45.4 MB：base v2、interventions、7 个 G2 套件与 manifest）被有意排除。上一阶段 `runs/phase0/.../visible|oracle` 同样未纳入。

为什么可以排除：所有数据都由 `mdl/phase0c/data.py` 从固定种子确定性生成；生成器代码、配置与种子在本仓库内，结果已在完整交付包中由 SHA-256 清单核对。

重建命令（在仓库根目录；先按 `README.md` 建好带 torch 的 `.venv`）：

```bat
.venv\Scripts\python.exe -m mdl.phase0c data --run runs\phase0c\seed-20261220 --seed 20261220
```

或直接一键复跑数据 + 两个模型 + 评估：

```bat
.venv\Scripts\python.exe -m mdl.phase0c run --run runs\phase0c\seed-20261220 --seed 20261220 --force
```

数据目录布局与 G2 套件定义见 `docs/PHASE0C-TASKBOOK.md` / `docs/ARCHITECTURE.md`。若只需要查看本轮数字，不需要重生成数据：`reports/phase0c_report.md|json`、`reports/phase0c_analysis.json`、`models/*/eval_metrics.json` 已经随仓库提交。
