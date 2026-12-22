# D-CONTROLLER-AUDIT.md — Q1-R2.4 Task 1 原始 D 控制器完整审查与拆分

**日期**：2026-12-22  
**状态**：已实现 / 已运行 / 等价性与消融不变量已通过独立测试。  
**审查对象**：Q1-R2.3 冻结的 `mdl/q1_r2_3/policies.py::UncertaintyActivePolicy`（未修改，作为 reference）；拆分实现位于 `mdl/q1_r2_4/controllers.py`。  
**证据**：`runs/q1_r2_4/stage1/controller_audit.json`、日志 `runs/q1_r2_4/stage1/controller_audit.log`、测试 `tests/test_q1_r2_4_controllers.py`。

## 1. 完整调用链检查

原始 D 在 Q1-R2.3 的调用路径：

```text
generate_episode(seed, split, "D_uncertainty", model=..., decoder=...)
  -> UncertaintyActivePolicy.decide(obs_t, env.camera.to_dict(), model, decoder)
       -> reconstruction_error_map(frame, model, decoder, device)
            -> frames_to_tensor(frame)
            -> model.encode(x)
            -> S3 decoder(e) -> sigmoid RGB reconstruction
            -> per-pixel RGB MSE
       -> saliency_from_error(frame, err, novelty_weight=0.35)
            -> 边框 2px 颜色中位差（novelty fallback）
            -> 重构误差与 novelty 归一化加权（仅当误差峰/中位≥2 时使用重构项）
            -> 高响应区域面积、质心、spread
       -> target_zoom 初值（仅第一帧按显著图面积估计视在直径）
       -> 输出 {pan_x, pan_y, zoom, stop}
  -> CameraEnv.step(action) -> 新帧 / camera_state_sensor / 可见 event
```

审查了 `policies.py`、`experience.py`、`model.py`、`train` 路径的实际参数传递：

- `generate_episode` 在调用 D 控制器时只传 `obs`（当前可见帧）、`env.camera.to_dict()`（设备状态反馈）、`model/decoder`（当前模型输出）；**不传 `scene`、`oracle`、`truth` 或任何对象真值**。
- `CameraEnv.truth()` 只用于生成经验日志中的 oracle 字段和独立评估；不在 `decide` 链中被访问。`scene`/`truth` 中的对象坐标、形状、颜色、track_id、mask/bbox 均未进入控制器。
- 模型 `ExperienceEncoder`/S3 decoder 只用可见帧训练（无标签、无 Oracle）；控制器读取的是其当前重建误差，不读取任何标签。
- 无外部预训练权重、无未来帧、无验证/Test 数据进入控制器。

## 2. 八个审查问题的直接回答

| 问题 | 回答 | 证据/边界 |
|---|---|---|
| 1. 是否使用对象面积估计？ | **是—但只是当前帧显著图的视在面积，不是 Oracle 对象面积** | `area_frac = mean(saliency >= 0.5*peak)`，`approx_diameter=2*sqrt(area_px/π)`；仅在 episode 第一帧用它设置固定 `target_zoom` |
| 2. 是否使用对象直径估计？ | **是—由上述显著图面积估算的视在直径**，目标直径固定 58px | `target_zoom=clip(log_4(58/d_est),0,1)`；没有真实半径/bbox 输入 |
| 3. 是否使用视觉新颖度？ | **是** | 边框 2px RGB 中位作为背景估计，novelty 与 S3 重建残差按 1.0:0.35 融合；误差不可分时只用 novelty |
| 4. 是否使用历史观察？ | **仅极少的 episode 内状态**：第一帧决定 `target_zoom` 后固定；stop 后保持；没有前帧特征、光流或对象记忆 | 代码无 `prev_frame` 输入；`decide` 签名及调用链确认 |
| 5. 是否读取对象中心？ | **否 Oracle 中心；只读取当前帧显著图质心 `(cx,cy)` 作为 pan 目标** | pan 目标为归一化图像坐标，不是隐藏真值坐标；不使用 bbox/mask |
| 6. 是否使用任何 Oracle 信息？ | **否** | 控制器签名无 scene/env/oracle/truth；调用链无 truth 字段；oracle 仅后验写日志/评分 |
| 7. 放大与移动是否互相依赖？ | **是，存在结构耦合**：目标 zoom 由初始显著图面积决定；只有初始 `zoom≈0` 且质心偏移 >4px 时 pan；一旦放大，不再重新 pan；目标达到后 stop | 见 §3 拆分；D 的组合行为不是简单相加，原 D 是“先居中后放大”的仲裁 |
| 8. 什么条件下停止？ | 当前 `zoom >= target_zoom - 1e-6` 时输出 stop；之后剩余动作位固定为 stop（仍数观察） | `target_zoom` 在 [0,1]；若目标为 0 则第一步即 stop |

**结论**：D 是人工设计的 **novelty/uncertainty footprint 控制器**，不是学习得到的策略；但它的决策路径在调用链层面没有读取 Oracle/对象身份/真实中心/人工标签。其“面积/直径/中心”均为可见帧上显著图的统计，不是对象真值。

## 3. 拆分：Zoom Controller / Pan Controller / 组合仲裁

### 3.1 拆分接口

- `ZoomOnlyController`（B 使用）：仅调用 `ZoomController`。第一帧由显著图面积选 `target_zoom`；在 `zoom<target_zoom` 时输出 `zoom=min(0.5,target-zoom)`（至少 0.05）；达到目标后 stop。**不输出任何 pan**；即使对象不在中心也直接放大（这是关闭 pan 后的消融定义）。
- `PanOnlyController`（C 使用）：仅调用 `PanController`。在 `zoom<=1e-6`（初始 zoom 固定 0）且显著图质心偏移 >4px 时，按原公式输出 pan；否则 stop。**zoom 永远为 0**，不改变观察范围。
- `CombinedActiveController`（D 使用）：共享第一帧 `target_zoom`；先看 Zoom 是否已到目标→stop；否则若 Pan 活跃（zoom=0 且偏移>4px）→pan；否则→zoom。它与原 D 的 if/elif 顺序完全一致。
- A_fixed：全零动作；E_matched_zoom（见 R2.4 协议）：固定初始 zoom 为匹配值、无 pan、全零动作。

### 3.2 等价性证明（实际运行，不是口头）

`tools/q1_r2_4_audit_d.py` 在 6 个独立场景、每个 8 步、使用 R2.3 D checkpoint（`runs/q1_r2_3/dev/D_uncertainty/seed-1001.pt`）逐决策比较原 `UncertaintyActivePolicy` 与新 `CombinedActiveController`：

- 比较决策数：**48**；
- 最大动作绝对差：**1.085×10⁻⁸**（CUDA 重复前向的浮点核噪声，远低于动作精度）；
- stop 标志不一致：**0**；
- 相机状态最大差：**1.227×10⁻⁸**；
- 像素最大差：**0**；
- `all_checks_ok = true`。

`tests/test_q1_r2_4_controllers.py` 在 5 个场景逐动作比较原 D 与新组合（允许 1e-6 浮点误差），并验证 B 的 pan 输出恒为 0、C 的 zoom 输出恒为 0；独立运行通过。

### 3.3 结论与边界

- 拆分后 D 的行为与原 Q1-R2.3 D **在浮点噪声范围内完全一致**；不改变 R2.3 已报告的 D 结果，也不改其配置。
- 这证明的是“相同规则被正确拆成两个可关闭的部分”，**不是**“D 已经学会观察”。D 的目标尺度、中心化、停止与 novelty/uncertainty 规则仍是人工工程先验。
- 在 R2.4 正式比较前，D（Combined）与 B/C 分别由同一份拆分代码构造；D 的旧实现保留只用于审计/等价回归，不参与新实验的策略选择。
