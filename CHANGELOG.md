# Changelog

## 1.0.0

- 首个发布版本（插件 ID：`chiho.slowpoke` / 火星救援）：纯 MaiBot 1.5 官方 SDK 实现，零外部插件依赖、不修改宿主。
- 支持 L0（`OBSERVE` 零阻塞入站、URL 归一化、图片 SHA-256、基于 `image.get_by_hash` 的 64 位 dHash）、L1（复用宿主 `Images` 图转文 + 短等待与 `maisaka.planner.before_request` 懒补录 + 原生 Embedding 向量召回）、L2（Gemini Decision 2 / Jev / MAI Decision 1 五分类精判）、L3（实时人设 + 独立轻量模型吐槽 + 主 Planner 一次性防重提示）。
- 提供 `/火星救援`、`/火星救援 开启`、`/火星救援 关闭` 命令与严格按 `session_id` 隔离的 SQLite 索引。
