# CLEAN-CLONE-VERIFICATION.md — Q1-R2.4 干净克隆验收记录

**日期**：2026-12-22。**状态**：已通过（GitHub 远端干净克隆 + 全量双环境测试 + FROZEN/source-hash 校验 + 固定种子重生成 + 判决记录核对）；本记录随后作为 docs-only 提交推送。

## 1. 验收对象
- 仓库：`https://github.com/2806577488/MDL`
- **被验收代码/数据提交**：`6e6b29009e8a6cc924e952e0f4bd5cebb33f8228`（`Keep Q1-R2.4 frozen source/evidence LF-stable for clean-clone hash verification`），父提交 `3caa26e`（`Q1-R2.3` 之后完整的 Q1-R2.4 代码/实验/报告/checkpoint 提交）。
- 干净克隆目录：`C:\Users\Administrator\Documents\deepseek-harness\default-workspace\MDL-github-clean-r24`。
- 验收前：`git rev-parse HEAD` = `6e6b290...`；`git status --porcelain=v1` 为空。
- 三次推送：`35e4b10..3caa26e`（Q1-R2.4 实验/报告）、`3caa26e..6e6b290`（LF 属性）；随后本记录作为 docs-only 最终推送。Token 仅在 push 进程内存中计算临时 auth header，未写入 remote/config/仓库文件/日志。
- **行尾修复说明**：第一次从 GitHub 克隆 `3caa26e` 时，FROZEN.json 中对源码/Stage1 JSON 的 raw-byte sha256 因 Windows `core.autocrlf=true` 的 CRLF 检出而全部不匹配；这不是代码/数据语义变化。加入 `.gitattributes`（`6e6b290`：Q1-R2.4 的冻结源码、Stage1/Test JSON、docs 强制 `eol=lf`）后重新全新克隆，所有哈希核对通过。该修复仅改变检出换行，不改变任何实验数值/阈值/策略。

## 2. 最终干净克隆全量测试
在克隆根目录运行（代码/数据/checkpoints 均来自 GitHub；torch 环境使用工作区父目录 `.venv` 的可执行文件，但 `cwd`=克隆根）：
```bat
"C:\Users\Administrator\Documents\deepseek-harness\default-workspace\.venv\Scripts\python.exe" -m unittest discover -s tests -v
"C:\Users\Administrator\.dsh\dsh-runtimes\dsh-next-primary-runtime\dependencies\python\python.exe" -m unittest discover -s tests -v
```
| 环境 | 结果 | skipped | 主仓库收集日志 |
|---|---:|---:|---|
| torch 2.9.1+cu130 `.venv` | **Ran 252 tests — OK** | 1（既有 Phase0C 生成数据未上传 R1 registry 测试） | `runs/q1_r2_4/clean_github_tests_torch.log` |
| bundled Python（无 torch） | **Ran 252 tests — OK** | 10（既有 6 + R2.3 sensorimotor 2 + R2.4 controller 2） | `runs/q1_r2_4/clean_github_tests_bundled.log` |

- 新增 `tests.test_q1_r2_4_experience` 4 项在两环境通过；`tests.test_q1_r2_4_controllers` 2 项在 torch 环境通过、bundled 按设计跳过。
- 测试通过只证明工程可运行，不代表认知/主动观察能力通过；结果仍按 FROZEN 判为停止路线。

## 3. 哈希/重生成/判决核对（最终克隆）
- `FROZEN.json` 的 `source_hashes`（controllers/experience/policies/camera/model/probes/evaluate/efficiency）逐个核对：**全部匹配，mismatch=[]**。
- FROZEN 的 `hash_of_stage1_summary`、`hash_of_matched_zoom`：**均匹配**。
- `tools\q1_r2_4_verify_regeneration.py`（torch 环境）：退出码 0；`two_generations_equal=True`、`replay_all_equal=True`、`arrays_all_exact_equal=True`、`same_scene_as_A_all=True`、`matches_previous_record=True`；`formal_test_record_check`: `test_summary_exists=True`、`all_strategy_seed_records=25/25`、`summary_has_all_five=True`；日志 `runs/q1_r2_4/clean_github_regeneration.log`。
- `tools\check_doc_links.py`：`checked 200 relative links; all relative links resolve`。
- `test/summary.json`：`seeds=[2501..2505]`、五策略齐全、`n_model_runs=25`；`test/verdicts.json`: `recommend_stop_active_observation_route=True`，触发 `Q2_pan_no_clear_contribution`、`advantage_only_in_canonical_view_not_full_frame`、`D_geometry_or_retrieval_unsupported`、`functional_reuse_not_supported`；`Q1_E_explains_most_D=False`；`Q1 dynamic_zoom_only_suffices=true`；`Q4_dynamic_controller_value_beyond_fixed_zoom=true`（但文档明确 E 受限混杂、D−C 仅 +1.62pp<5pp，不能作实际独立/学习策略声明）。
- 验收后执行 `git checkout -- runs/q1_r2_4/regeneration_record.json` 恢复被验收提交字节；`git status --porcelain=v1` 为空。没有正式 Test 缺失/伪造：25 个 Test checkpoint 与 metrics JSON 全部来自 GitHub 克隆。

## 4. 最终不声称事项
- 不声称模型学会主动观察、形成稳定对象概念/恒常性/身份连续性或已通过认知门槛。
- E 的 z*=1.0 在接口上限饱和（可见率 35.33%、裁切 87.47%），不是完美等尺度对照；D−E 的 +9.63pp 有覆盖混杂。
- Full Frame 五策略≈随机（D 28.37%）、D Canonical AUROC .5930/ARI .1119 未过、functional 22.75%≈chance、补充连续性≈chance；按预注册规则停止当前主动观察路线。
- 所有 Stage1 结果仅诊断；正式结论只用 5 个独立正式种子 2501–2505。R2.4 未复用 R2.3 测试数据；旧 R2.3 限制仍适用于旧报告。
- 本记录为最终 docs-only 推送；被验收的代码/数据/checkpoint 均来自 `6e6b290`。
