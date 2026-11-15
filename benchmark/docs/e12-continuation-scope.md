# E12 接续的当前范围覆盖说明

> **已废止（2026-10-18）**：旧 E12 运行的响应由过时代码产生，已按用户决定退出本 benchmark（见 `manifests/legacy-e12-retired.json`），`scripts/import_e12.py` 已停用。下文关于接续、导入和保留旧响应的要求不再适用，仅作历史记录。

用户最新决定是整个 benchmark 仅保留 E0–E4。本文件覆盖历史任务书中纳入桥接题和旧 U/D 的范围要求；运行安全、保留已保存响应、真实结果与离线检查分离等要求继续有效。

- 正式版本：`sokostate-e0-e4`；正式输入组仅 E0/E12/E3/E4，分别 1125/2400/600/960，共 5085 条。
- E1/E2 同时读取一条 E12 输出，分别评分。不建立另一批 E2 推理。
- 正常运行时，原 `sokostate-v06-integrated` 目录只执行既有只读 status/sync 和授权后处理；保留现有监督器与 worker。不得因为本次范围迁移执行 launch/deploy、修改冻结文件或重发响应。
- 原同步成功后，从正式目录执行 `scripts/import_e12.py --source ../sokostate-v06-integrated`。核对正式与兼容 raw 哈希、正式 ID 集合及题目一致性，再更新正式版 `bench.py status`。
- 本次迁移时原监控状态为 PAUSED。保存范围更新时维持 PAUSED；只有用户授权恢复后才恢复定时运行。
- 若监控运行，每次核查仍遵守用户要求给出完整中文进度，不因未达里程碑静默。成绩必须标明所对应的分析快照。
- E12 全量保存并完成原运行验收后，在正式目录分析 E12：`bench.py analyze --source real --task E12`。需要的既有 POST 错误分析可在原位置产生，但当前报告的正式任务表只列 E0–E4。
- E12 验收继续要求 2400 条正式、20 条兼容独立统计、零在途、worker 退出、原 runtime_enabled=false，以及严格评分、完整配对、错误图册、补充分析和包校验。完成 E12 不意味着 E0/E3/E4 已实际评测。
- E0/E3/E4 维持真实记录支持的状态；没有生成时为 NOT_RUN。本次范围迁移不授权额外启动模型。
- 旧 U/D、E2_PLAYER、E3_BRIDGE 不参与正式清单、分母、缺口、曲线、验收或结果包。原始文件只留在历史整合工程，不删除。
- 当前发布使用正式目录的 `scripts/package.py`；原 `scripts/package.py` 生成的混合历史包不再作为当前 benchmark 交付。
