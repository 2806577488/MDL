# Q1-R2.6 known implementation issues, fixes and re-run record

1. **Hard-twin evaluator key mismatch (initial Stage B run)**
   - Observed: `hard_primary` had `hard_n=0` / `hard_rank1=None` although oracle hard twins exist.
   - Cause: `episode_oracle["initial_objects"]` used int keys while evaluator/cv read str keys; `cur_init` empty -> hard=false.
   - Fix: `oracle_observation.extract_episode_observations` stores `initial_objects` with str keys; reran prepare -> run -> evaluate.
   - Evidence: final `stage_a_audit.json` all checks true; final hard_n=1698 pooled, hard Rank-1 values populated. The pre-fix output is not used as a result; error/cause/fix/re-run are recorded here.

2. **Evaluator track-quality obs key TypeError**
   - Observed: `TypeError: unhashable type: 'numpy.ndarray'` at track-quality loop because `tr.observations` (DetectionObservation objects) were used as ledger keys.
   - Fix: use `o.obs_id` for ledger lookup; rerun failed fast (no new data), then reran run/evaluate.

3. **Per-episode tracker counter scope NameError**
   - Observed: `NameError: name 'ep_trk' is not defined` after adding per-plan quality rows; initialization had landed in the meta-helper loop instead of the track-quality loop.
   - Fix: initialize `ep_trk` inside the per-episode track-quality loop; reran.
   - Final per-plan track quality is in `runs/q1_r2_6/summary/summary.json.track_quality.by_plan`.

4. **Per-plan history-quality decomposition**
   - After the above fixes, added per-episode tracker counts and per-plan aggregation to explain the overall mixed/wrong-recovery rates. This is evaluator reporting only; no builder/matcher parameter/threshold changed.

No protocol/threshold/tau/history-builder parameter was changed after Stage A; no method was selected based on results; no test seeds were read.
