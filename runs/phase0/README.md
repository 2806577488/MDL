# Phase 0A/0B 数据未纳入此 Git 仓库

本目录的两个种子目录（`seed-20261220/`、`seed-20261221/`）只保留了 `artifacts/`（评估报告、基线原型模型 JSON）与 `run_manifest.json`；生成的 `visible/`、`oracle/` 数据（合计约 46.9 MB）未提交。

要重建 Phase 0A/0B 正式运行（仅需 numpy + Pillow，不需要 torch）：

```bat
python -m mdl.cli run --run runs\phase0\seed-20261220 --seed 20261220 --force
python -m mdl.cli run --run runs\phase0\seed-20261221 --seed 20261221 --force
```

结果应与仓库内 `artifacts/eval_report.md` 一致；更详细说明见 `docs/PHASE0-REPORT.md` 与 `README.md`。
