# 火星救援（`chiho.slowpoke`）

面向 **MaiBot 1.4.0+ / 1.5** 的纯原生群聊“火星救援 / 旧闻旧图重发检测”插件：完全基于官方 `maibot_sdk` 能力构建，零外部插件依赖、不修改宿主、不阻塞入站、不重复调用 VLM，用贴合当前人设的短句吐槽提醒群友发了群里早讨论过的旧闻或旧图。

## 核心特性

1. **四层低耗防误报流水线**
   - **L0 零模型硬查重**：`chat.receive.after_process` 采用纯观察模式（`OBSERVE`），零阻塞入站主链；同群规范化 URL（B 站 BV/av、X/Twitter/fxtwitter、知乎及去追踪参数链接）、同群图片 SHA-256、64 位感知差分哈希（dHash，优先通过官方 `image.get_by_hash` 读取图片字节，必要时回退安全校验后的同机 `data/images`，抓微信/QQ 二次压缩与微裁切旧图）。
   - **L1 复用宿主图转文 + 短等待懒补录 + 原生向量粗召回**：通过官方 `database.get("Images")` 复用 MaiBot 已有 VLM 图转文结果（独立异步等待池短时等待，默认 15s；若超窗不死等，由后续消息或 `maisaka.planner.before_request` 在宿主视觉刷新后自动零轮询懒补录历史索引与向量，不二次调 VLM），调用原生 `llm.embed` 存入按 `session_id` 严格隔离的本地 SQLite；支持纯文本 ↔ 图片描述跨模态召回。
   - **L2 Decision 5 分类精判**：对向量或边缘 dHash 候选调用低延迟 Decision 模型，把「真火星（`same_news_or_meme`）」与「同事件新进展」「同主题日常讨论」「主动玩梗回顾」「无关误召回」明确区分。支持：
     - Google **Gemini Decision 2**（官方端点或自定义反代）
     - **OpenRouter**（`typesafe/jev-1.16` 等）
     - **TypeSafe Jev**（`jev-1.16.0`）
     - **MAI Decision 1**（Azure Foundry Decisions API）
   - **L3 主回复优先**：利用 Planner 和 Replyer 注入事实，按消息关联发送结果。静默、未回复或发送失败时由轻量模型兜底。

2. **开箱兼容与防扰民**
   - 同时兼容 MaiBot 默认无标签 VLM 描述与带 `【分类】` 前缀的自定义识图提示词（自动剥离截图中的手机状态栏/平台按钮/水印等 UI 壳子后入向量与精判，并自动排除 `插图/COS/壁纸/梗图/照片/动画/不确定` 的文本向量召回以防泛化误报）。
   - 严格按 `session_id` 跨群隔离，内置最小时间差（默认 30 分钟）、同人短时豁免（默认 2 小时）、单群冷却（默认 180 秒）、同事件持久化去重（默认每条情报本群只出警一次，重启不丢失）、裸图/裸链命中挂起等追话判意图（默认 60 秒）、纯观察模式（`observe_only`）以及可选的 `frequency_adjust == 0` 静默联动。

## 场景示例

以下按默认生产配置（`min_age_minutes=30`、`ignore_same_sender_hours=2`、`group_cooldown_seconds=180`、`event_dedup_seconds=0`、`followup_hold_seconds=60`、`decision.enabled=true`）说明常见群聊场景的实际行为：

| 场景 | 结果 | 原因 |
|---|---|---|
| A 发 B 站/X 链接（含追踪参数）→ 2 小时后 B 发裸 BV 号或同条链接 | ✅ 吐槽提醒 | L0 URL 归一化命中，0 模型开销直接触发 |
| A 发图片 → 1 小时后 B 发微信/QQ 二次压缩后的同一张图 | ✅ 吐槽提醒 | L0 64 位 dHash 感知哈希命中（`dist <= 4`） |
| A 发带 BV 号/链接的导视图 → 2 小时后 B 发该 BV 链接 | ✅ 吐槽提醒 | 自动从图转文提取归一化 URL/BV 入 L0 索引 |
| A 发公告截图 → 3 小时后 B 用纯文字复述同一条情报 | ✅ 吐槽提醒 | 复用宿主 VLM 描述跨模态向量召回 + Decision 确认为 `same_news_or_meme` |
| A 发日/英文官推公告（含主视觉海报）→ 3 小时后 B 搬运中文二手快讯 | ✅ 吐槽提醒 | 公告关键词放行海报入向量 + 跨语种低门槛召回（`0.52`）+ Decision 确认 |
| A 发大段未翻译日文生肉访谈 → 2 小时后 B 发完整中文熟肉精翻 | ❌ 不提醒 | Decision 判为有价值翻译补充（`same_event_new_update`），不误伤汉化 |
| A 发新闻 → 2 天后 D 像第一次看到一样再次分享 | ✅ 吐槽提醒 | 仍在 `max_age_days=14` 回溯窗内且 Decision 判定为真火星 |
| A 发新闻/图片 → 15 分钟后 B 重发同一内容 | ❌ 不提醒 | 未超过最小间隔（`< 30 分钟`），避免同一轮讨论误报 |
| A 发图片/链接 → 1 小时后 A 自己重发 | ❌ 不提醒 | 同一发送者 2 小时内豁免（`ignore_same_sender_hours=2`） |
| A 发某作品定档新闻 → 2 小时后 B 发新 PV / 追加声优 | ❌ 不提醒 | Decision 判为同事件新进展（`same_event_new_update`） |
| A 发某角色情报 → 2 小时后 B 聊同一部作品的其他剧情 | ❌ 不提醒 | Decision 判为同主题日常讨论（`same_topic_discussion`） |
| A 发旧闻/老梗 → 2 天后 B 主动引用玩旧梗、翻旧账 | ❌ 不提醒 | Decision 判为主动回顾玩梗（`callback_or_quote`） |
| A 发旧情报截图 → 2 小时后 B 发同情报图并在 1 分钟内追问「人设是谁」或感慨讨论 | ❌ 不提醒 | 裸图/带图命中先挂起收集同发送者追话，经细节提问快路径或 Decision 判定非搬运意图后撤警 |
| A 转发一段外群逆天/抽象乐子聊天记录 → 不久后 B 再次转发同一段（含少截几句或套娃折成 `[xml]`） | ✅ 立刻出警 | 首次转发仅入库不出警；重复命中且 Decision 确认为搬屎时跳过最小间隔与挂起，带「重复搬屎」罪名立刻提醒（正常榜单/攻略/技术讨论不触发搬屎） |
| A 发【插图】/【壁纸】/【COS】→ 2 小时后 B 发另一张相似画风图 | ❌ 不提醒 | 命中 `skip_vector_image_categories`，不进文本向量仅保留哈希查重 |
| A 群发过新闻 → 2 小时后 B 群有人发同一条 | ❌ 不提醒 | 严格按 `session_id` 跨群隔离，互不串群 |
| 刚触发过火星吐槽 → 1 分钟后同群又有人火星，或 2 小时后再撞同一条已出警情报 | ❌ 不提醒 | 处于单群冷却（`< 180 秒`）或已触发持久化同事件去重（`event_dedup_seconds=0` 时每条情报只出警一次） |
| A 发纯表情包 → 群友多人复读 | ❌ 不记录 | 纯表情包自动过滤，不写入索引 |
| A 发 `"?"` / `"哈哈"` / `"签到"` / `"666"` 等短句或水群口癖 | ❌ 不记录 | 过滤水群词且未达最小有效字数（`< 12 字`） |
| A 发 `"/火星救援"` / `"/帮助"` 或群消息撤回等系统通知 | ❌ 不记录 | 命令消息、系统通知与机器人自发消息自动跳过 |

## 公开事件核查（固定句式触发 + 24 小时已分享资讯防跟问）

专注可查证的公开信息，不专门识别或追踪群内小道消息：

- **仅三类固定后知后觉句式触发**：明确迟知（`才知道`/`刚发现`/`才听说` 等）、后知后觉（`原来`/`后知后觉`/`我是不是火星了`）、惊讶确认（`居然`/`竟然` 搭配问叹语气）。普通追问（如“超炮新PV出了？”“什么时候动画化的？”）、单句感叹与“已经/出了/官宣了”均直接放过，严格控制模型调用。
- **24 小时已分享事件防跟问 + 单次 Decision 4 分类**：命中固定句式后，先查分群重复核查缓存与近邻快速跟问，未命中则复用单次 Embedding 召回同群过去 24 小时内常规已入库的公开资讯/图转文 Top 3（抗刷屏数百条），每条候选最多保留 120 字。指代不明时附最近两条群聊，主体明确且有候选时不附聊天，未召回候选时从最近六条中最多选两条公告。一次请求交给 Decision 区分 `verify`（疑似后知后觉）/ `recent_followup`（近期已分享跟问）/ `new_update`（同一主体新进展）/ `other_skip`（咨询、玩梗、传闻或指代不明）。每群每分钟最多请求两次 Decision 意图判断。
- **分群有界重复核查缓存**：按 `session_id` 隔离、有容量上限的短期缓存，分别记录近期跟问（6h，封顶为 24h 剩余时长）、已提交核查（180s，含 Planner 接手）、静默核查已发送提醒（2h）与无可靠证据（1h），多人连续问同一事件时避免重复调用；网络超时或搜索报错绝不缓存。
- **搬运撞车独立运行**：原有图片、链接、资讯搬运撞车仍沿用独立 L0/L1/L2 链路（默认 30 分钟~14 天），不受 24 小时跟问冷却影响。

群聊记录只用于消歧和跳过提醒。纯文字跟问、感叹不会因为命中群内旧记录就出警。普通咨询、传闻、调侃和无法消歧的提问跳过。图片、链接和资讯搬运仍按原有重复检测规则处理，默认回看 14 天。

通过意图判断后，插件向主 Planner 注入一次核查指引，要求找到可靠公开证据再提醒。工具列表和授权仍由宿主管理，模型自主选用当轮可用工具。只对匹配的请求等待最多 1.2 秒。核查意图返回较迟时，可在后续工具轮补入。Planner 已选择回复或等待时不重复发起核查。Planner 在 4 秒内没有接手且群频率大于零时，可通过宿主主动任务请求核查一次，回复与否由 Planner 决定。

在 `[detection]` 中可设置下列字段。

- `verification_enabled` 默认开启公开事件核查。
- `verification_prompt` 自定义核查侧重点、来源偏好和语气，例如“优先核对首发公告和更正记录，只给一句简短提醒”。无需填写工具名。指引同时用于静默旁路的证据判断，旁路发送文本使用固定格式。
- `verification_min_days` 默认 7 天，只适用于可查证的公开消息。不能把开播日、页面更新日或本群讨论日当成首次官宣时间。
- `verification_proactive` 默认开启非静默群未进入 Planner 时的主动任务。关闭后只等正常规划。
- `verification_web_fallback` 默认开启静默群官方联网核查。开启 `scope.respect_zero_frequency` 后静默群完全跳过提醒。`roast.observe_only` 下不发起核查任务或发送消息。

静默群不会主动唤醒 Planner。旁路只把从提问提取的检索词交给宿主联网服务，不附群聊上下文。必须有带日期的早期来源、摘录和链接，轻量模型核对同一事实并逐字选中证据后才可提示大约多久前已有消息。未配置联网、搜索失败、证据不足时跳过。第三方 Planner 工具无法在此旁路代为执行。自然规划路径依靠模型遵循核查指引，不能保证一定调用工具或回复。

群聊运行时不再创建、查询或写入旧资讯库，不运行批量总结，不维护作品名和别名。遗留数据原样保留，旧版手动离线导入接口仅供兼容，导入结果不参与提醒。

## 群聊命令与权限

| 命令 | 权限 | 说明 |
|---|---|---|
| `/火星救援` | `public` | 查看当前群开关状态、索引条数、Decision / 吐槽模型配置与命中统计 |
| `/火星救援 开启` | `operator` | 为当前群聊开启火星检测（受 `blacklist_groups` 约束，黑名单群需先移出黑名单） |
| `/火星救援 关闭` | `operator` | 为当前群聊关闭火星检测 |

`/火星救援 开启` 与 `/火星救援 关闭` 走 MaiBot 宿主的 `operator` 权限校验，默认仅管理员可用。可在宿主 `config/bot_config.toml` 中按以下任一方式授权：

```toml
# 方式一：授予插件管理员权限（同时拥有其他插件管理命令权限）
[plugin]
permission = ["qq:你的QQ号"]

# 方式二：仅放行本插件的开关命令
[plugin.command_permissions."chiho.slowpoke.mars_enable"]
allow_users = ["qq:你的QQ号"]

[plugin.command_permissions."chiho.slowpoke.mars_disable"]
allow_users = ["qq:你的QQ号"]
```

## 配置说明

参考 [config.example.toml](config.example.toml)，所有参数均可在 MaiBot WebUI 插件配置页中可视化编辑并热重载：

- `scope.mode`：默认 `whitelist`（手动 `/火星救援 开启` 按群启用），也可切为 `all`（用 `/火星救援 关闭` 或 `blacklist_groups` 屏蔽）。
- `detection.min_age_minutes` / `max_age_days` / `ignore_same_sender_hours`：火星回溯时间窗与同人重发豁免窗口。
- `detection.enable_forward_match` / `enable_forward_shitpost_check`：默认均开启；递归提取合并转发聊天记录指纹入库查重，重复转发命中时调用 Decision 判定是否属于搬屎（确认为重复搬屎时跳过最小间隔与挂起立刻出警）。
- `detection.phash_min_age_minutes`：严格 dHash 匹配默认需间隔至少 60 分钟，同时满足通用最小间隔。设为 0 时只用通用间隔。窗口内仍可通过向量召回并交给 Decision；边缘 dHash 复核、SHA-256 和 URL 匹配沿用通用间隔。
- 多图消息只有在每张图都能按 dHash 一一匹配到同一条历史消息时，才会进入 dHash 查重结果。顺序不限，缺少任一张图的 dHash 时跳过该路径。SHA-256、URL 和向量仍独立匹配。
- `detection.vector_threshold` / `cross_lang_vector_threshold` / `extra_announcement_keywords`：同语种向量召回阈值（默认 `0.66`）、跨语种低门槛召回阈值（默认 `0.52`）及可选自定义公告关键词（命中中/日/英公告词时自动放行海报图与短公告入向量）。
- `detection.image_wait_seconds`：新图实时等待宿主 VLM 描述的最长秒数（默认 `15.0`），超窗自动转为后台懒补录。
- `decision.provider` / `api_base` / `api_key` / `model`：切换 Decision 精判后端，`api_base` 默认留空以自动匹配所选 provider 的官方端点；`api_key` 支持直填或 `env:环境变量名`（留空自动读取对应环境变量）。
- `roast.model_name` / `task_name`：配置吐槽使用的轻量模型（默认跟随 `fast_model`，不占用主 Replyer）。
- `roast.followup_hold_seconds` / `event_dedup_seconds`：裸图/裸链命中后挂起等待同一发送者补发提问或感慨的秒数（默认 `60.0`，`0` 关闭挂起）；同事件去重秒数（默认 `0` 表示每条历史情报本群只出警一次并持久化落库）。

## 能力权限说明

本插件仅声明并调用以下 12 项 MaiBot 1.5 官方能力，无 `api.call` 跨插件调用：

- `message.get_recent`：按群读取近期消息，用于识别跟问和消歧
- `maisaka.proactive.trigger` 在非静默群未进入规划时投递核查请求
- `web.search` 在允许的静默群调用宿主统一联网服务
- `database.get`：只读查询宿主 `Images` 表，复用 VLM 图转文与封禁/缺文件状态
- `image.get_by_hash`：按哈希读取图片字节计算本地 64 位 dHash
- `llm.embed`：调用宿主原生嵌入任务（默认 `embedding`）生成语义向量
- `llm.generate`：调用轻量模型生成吐槽或核对已有联网证据
- `personality.get_current`：实时读取机器人当前人设与说话风格（60 秒缓存，配置热更新自动失效）
- `config.get`：只读读取 `bot.nickname` 与 `bot.qq_account`
- `send.hybrid`：以引用回复方式发送火星吐槽
- `send.text`：发送命令回执，以及 `send.hybrid` 失败时的纯文本平滑降级
- `frequency.get_adjust`：可选检查群发言频率倍率，用于 `respect_zero_frequency` 静默联动

## 边界条件与契约事实

本插件严格按 MaiBot 1.5 官方能力边界设计，以下行为与约束请在使用前了解：

- **仅限群聊与严格跨群隔离**：私聊消息自动忽略；所有历史索引、查重、冷却与去重均严格按 `session_id` 隔离，A 群发过的内容在 B 群不会触发火星。
- **自动过滤对象**：自动跳过机器人自发消息、系统/撤回通知（`is_notify`、`notice-`、`[事件-`）、命令消息（含 `is_command`）、纯表情包与常见水群口癖（如 `草/哈哈/666/nb` 等）；纯文本在去掉裸 URL 后需达到 `min_text_length`（默认 12 字）才入向量索引。不会改写原消息的 `@` 组件，不影响宿主多机器人提及校验。
- **时间窗、冷却与去重持久化**：仅比对 `[min_age_minutes, max_age_days]`（默认 30 分钟 ~ 14 天）内的同群记录；同发送者在 `ignore_same_sender_hours`（默认 2 小时）内重发自己的内容不判火星；触发吐槽后受 `group_cooldown_seconds`（默认 180 秒，内存态）与 `event_dedup_seconds`（默认 `0`，按 `(session_id, origin_entry_id)` 持久化在 SQLite，重启不丢）限制，吐槽模型返回空结果时也会施加最长 60 秒短冷却。
- **裸图/链接挂起与意图复核**：裸图、裸链或仅配语气词的媒体消息初步命中火星后，先挂起等待最多 `followup_hold_seconds`（默认 60 秒，不占用群锁与主工作槽）；若同一发送者在窗口内补发细节提问或感慨点评，结合同条附言与追话走快速提问过滤或 Decision 复核撤警，避免借旧图发问时误出警。
- **VLM 耗时、并发预算与懒补录**：L0（URL / SHA-256 / dHash）0ms 即时执行；新图无缓存时宿主后台 VLM 通常耗时数秒，插件在独立等待池（并发上限 16，与 4 槽主工作池隔离，后台任务上限 128）内最多实时等待 `image_wait_seconds`（默认 15 秒）。超窗后不死等，由后续消息或 `maisaka.planner.before_request` 在宿主视觉刷新后自动执行零轮询懒补录（仅回看近 2 小时、单批最多 6 条、同群 15 秒节流）。**懒补录仅补齐历史索引与向量以供后续检测，不会事后倒追补发旧吐槽。**
- **图片合规、拒答与大文件约束**：`Images.is_banned=True` 的封禁图片直接跳过；VLM 拒答图片（如安全拒答话术）仍保留 L0 SHA-256 / dHash 精确查重，但跳过 L1 语义向量与文本摘要；单图超过 16 MiB 或 2500 万像素不计算 dHash；`image.get_by_hash` 受宿主 RPC 单帧预算限制，读取失败时仅在同机且通过 `data/images` 路径穿越校验的前提下回退本地读盘（独立容器/跨机部署若 `image.get_by_hash` 超帧则该大图跳过 dHash）。
- **URL 与消息结构覆盖边界**：L0 URL 归一化支持 B 站 BV/av、X/Twitter/fxtwitter/vxtwitter/fixupx、知乎问答，自动去除常见追踪参数并保留 `page`/`post_id`/`pid` 等业务参数，同时提取图转文及合并转发聊天记录内的 URL、BV 号与内容指纹。**当前不展开 `b23.tv` 等短链跳转，也不解析 QQ JSON 分享卡片内部链接。**
- **Decision 精判 Fail-Closed 容错**：未配置可用 API Key、单次请求超时（默认 3500ms；若使用海外或 Serverless 反代建议调至 5000~8000ms）、响应结构异常或触发熔断（HTTP 401/403/429 或连续 3 次失败后暂停请求 60 秒）时，L1 向量与边缘 dHash 候选一律静默放弃，不降级直发以防误报；L0 确定性命中默认直接确认（开启 `verify_deterministic_hits=true` 时同样遵循 fail-closed）。
- **吐槽模型与主 Planner 协同**：旁路默认使用 `fast_model`。主模型收到事实并成功发送后取消旁路。旁路成功后向关联消息追加一次性防重提示。
- **数据存储与清理策略**：索引与群开关持久化在插件数据目录 `<data_dir>/slowpoke.sqlite3`（SQLite WAL 模式，随 `data_dir` 迁移）；每群每写入 20 条自动按 `max_age_days` 与 `max_records_per_session`（默认 3000）清理旧记录，长期无新消息的静默群不会主动触发后台清理。

## 兼容性与开发测试

- 宿主版本：MaiBot `1.4.0 ~ 1.5.99`（SDK `2.20.0 ~ 2.99.99`）
  - `1.4.0 ~ 1.4.8` 无 `image.get_by_hash` 时自动平滑回退同机 `data/images` 安全读盘；
  - `1.4.0 ~ 1.4.5` 未配置 `fast_model` 任务时吐槽自动回退 `utils`；旧版 SDK 参数签名与无 `ctx.personality` 均内置兼容回退。
- 依赖：`pillow>=10.0`、`httpx>=0.27`（可选 `numpy` 加速向量点积，未安装时自动使用纯 Python 回退）
- 运行离线单元测试：

```bash
python -B -m unittest discover -s tests -v
```

## 许可证

[MIT](LICENSE)
