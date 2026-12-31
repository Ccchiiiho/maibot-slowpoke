"""火星检测插件配置模型（纯 MaiBot 1.5 原生配置，适合商店开箱即用）。"""

from __future__ import annotations

from typing import Literal

from maibot_sdk import Field, PluginConfigBase


class PluginSection(PluginConfigBase):
    """插件基础开关。"""

    __ui_label__ = "基础开关"

    enabled: bool = Field(default=True, description="是否启用火星检测插件")
    config_version: str = Field(default="1.0.0", description="配置结构版本")


class ScopeSection(PluginConfigBase):
    """生效群聊与静默控制范围。"""

    __ui_label__ = "生效范围"

    mode: Literal["whitelist", "all"] = Field(
        default="whitelist",
        description="whitelist=仅白名单群生效（可用 /火星救援 开启 添加）；all=全部群生效（可用 /火星救援 关闭 屏蔽）",
    )
    whitelist_groups: list[str] = Field(
        default_factory=list,
        description="白名单群号列表（与 /火星救援 开启 运行时记录合并生效）",
    )
    blacklist_groups: list[str] = Field(
        default_factory=list,
        description="黑名单群号列表（优先级高于白名单）",
    )
    respect_zero_frequency: bool = Field(
        default=False,
        description="当该群的 MaiBot 发言频率倍率（frequency_adjust）为 0 时是否同时静默火星吐槽",
    )


class DetectionSection(PluginConfigBase):
    """L0 硬特征与 L1 向量召回参数。"""

    __ui_label__ = "检测与召回"

    verification_enabled: bool = Field(default=True, description="识别后知后觉的公开事件提问，由 Planner 自主选择工具核实")
    verification_prompt: str = Field(
        default="结合本轮群聊辨认所指事件，自主选择当前可用的检索工具核实。优先查原始公告或有明确日期的可靠报道，区分首次公布、后续进展和实际发生日期。确有旧消息时自然回应，附可核实的时间或出处，不挖苦。",
        description="核查指引，适用于 Planner 及有联网证据的静默旁路",
    )
    verification_min_days: int = Field(default=7, ge=1, le=3650, description="公开证据至少早于当前消息多少天才提醒")
    verification_proactive: bool = Field(default=True, description="非静默群未进入 Planner 时允许主动请求核查一次")
    verification_web_fallback: bool = Field(default=True, description="静默群可尝试宿主联网搜索，未配置或证据不足则跳过")
    min_age_minutes: float = Field(
        default=30.0,
        ge=1.0,
        le=1440.0,
        description="与历史原消息至少间隔多少分钟才算火星（避免同一轮讨论误报）",
    )
    phash_min_age_minutes: float = Field(
        default=60.0,
        ge=0.0,
        description="严格 dHash 匹配的最小间隔（分钟），0 沿用通用间隔。向量和边缘 dHash 复核不受此限制",
    )
    max_age_days: float = Field(
        default=14.0,
        ge=1.0,
        le=90.0,
        description="最多回看多少天内的同群历史记录",
    )
    max_records_per_session: int = Field(
        default=3000,
        ge=100,
        le=20000,
        description="每个群本地索引最多保留多少条记录",
    )
    min_text_length: int = Field(
        default=12,
        ge=4,
        le=100,
        description="纯文本消息进入向量检索的最小有效字数（含链接或图片的消息不受此限）",
    )
    min_image_description_length: int = Field(
        default=15,
        ge=4,
        le=200,
        description="图片描述进入文本向量检索的最短字数",
    )
    ignore_same_sender_hours: float = Field(
        default=2.0,
        ge=0.0,
        le=168.0,
        description="同一人多少小时内重发自己的内容不判火星（0 表示不豁免）",
    )
    enable_url_match: bool = Field(default=True, description="是否启用规范化 URL / BV 号 / 推文 ID 查重")
    enable_exact_hash_match: bool = Field(default=True, description="是否启用同群图片 SHA-256 精确查重")
    enable_phash_match: bool = Field(default=True, description="是否启用同群图片 64 位感知哈希（dHash）查重")
    enable_forward_match: bool = Field(default=True, description="是否启用合并转发聊天记录指纹查重与入库")
    enable_forward_shitpost_check: bool = Field(
        default=True,
        description="命中重复转发聊天记录时，是否调用 Decision 检测是否在搬屎（确认为重复搬屎时跳过最小间隔与挂起，立刻出警）",
    )
    phash_strict_distance: int = Field(
        default=4,
        ge=0,
        le=16,
        description="dHash 汉明距离 ≤ 该值直接判为同图（无需再走 Decision）",
    )
    phash_review_distance: int = Field(
        default=10,
        ge=0,
        le=20,
        description="dHash 汉明距离介于 strict 与 review 之间时送交 Decision 复判",
    )
    enable_vector_match: bool = Field(default=True, description="是否启用文本与宿主图转文 Embedding 向量粗召回")
    embedding_task: str = Field(
        default="embedding",
        description="调用 MaiBot 宿主的嵌入任务名（默认 embedding）",
    )
    vector_threshold: float = Field(
        default=0.66,
        ge=0.50,
        le=0.98,
        description="同语种普通消息的向量余弦相似度最低阈值（达到后送交 Decision 精判）",
    )
    cross_lang_vector_threshold: float = Field(
        default=0.52,
        ge=0.35,
        le=0.90,
        description="跨语种（如日/英原文↔中文搬运）时的向量粗召回最低阈值；设为 ≥ vector_threshold 表示不放宽",
    )
    vector_top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="每次向量粗召回最多送入 Decision 的候选条数",
    )
    image_wait_seconds: float = Field(
        default=15.0,
        ge=0.0,
        le=120.0,
        description="单条新图实时等待宿主原生 VLM 首看描述的最长秒数（超时不死等，后续随 Planner/消息自动懒补录；L0 同图查重 0ms 不等待）",
    )
    skip_vector_image_categories: list[str] = Field(
        default_factory=lambda: ["插图", "COS", "壁纸", "梗图", "照片", "动画", "不确定"],
        description="若宿主图转文带【分类】标签且命中本列表，则跳过文本向量召回（仅保留 SHA-256 / dHash 防误报）；命中资讯公告关键词时会自动放行配图入向量",
    )
    extra_announcement_keywords: list[str] = Field(
        default_factory=list,
        description="可选：追加自定义资讯/公告关键词（与内置中/日/英公告词合并，命中时放行配图与短公告入向量并放宽跨语种召回）",
    )


class DecisionSection(PluginConfigBase):
    """L2 Decision 精判模型配置（支持 Gemini Decision 2 / Jev / MAI Decision 1）。"""

    __ui_label__ = "Decision 精判"

    enabled: bool = Field(default=True, description="是否启用 Decision 模型对疑似火星候选做 5 分类精判")
    provider: Literal["gemini_decisions", "openrouter", "typesafe", "mai_decisions"] = Field(
        default="gemini_decisions",
        description="Decision 后端：gemini_decisions / openrouter / typesafe / mai_decisions",
    )
    api_base: str = Field(
        default="",
        description="Decision API 端点 URL（留空自动使用对应 provider 默认端点；支持自定义反代）",
    )
    api_key: str = Field(
        default="",
        description="API Key（支持直填或 env:VAR_NAME；留空将按服务商读取环境变量或自定义代理内置 Key）",
    )
    model: str = Field(
        default="gemini-decision-2",
        description="Decision 模型名（如 gemini-decision-2 / typesafe/jev-1.16 / MAI-Decision-1）",
    )
    proxy_url: str = Field(
        default="inherit",
        description="HTTP 代理；inherit 继承系统环境变量，留空直连",
    )
    timeout_ms: int = Field(
        default=3500,
        ge=500,
        le=15000,
        description="单次 Decision 请求超时（毫秒）",
    )
    min_confidence: float = Field(
        default=0.80,
        ge=0.50,
        le=0.99,
        description="判定为 same_news_or_meme 所需的最低校准概率",
    )
    verify_deterministic_hits: bool = Field(
        default=False,
        description="URL / 精确哈希 / 严格 dHash 命中后是否也再过一次 Decision 复核",
    )


class RoastSection(PluginConfigBase):
    """L3 人设吐槽生成与防扰民配置。"""

    __ui_label__ = "人设吐槽"

    planner_first: bool = Field(default=True, description="优先交给主回复，静默或未回复时旁路兜底")
    model_name: str = Field(
        default="",
        description="可选：指定生成火星吐槽的具体模型名（在模型目录中定义）；留空则使用下方 task_name",
    )
    task_name: str = Field(
        default="fast_model",
        description="当 model_name 留空时使用的 MaiBot 模型任务名（默认 fast_model，不占用主 replyer 模型）",
    )
    temperature: float = Field(default=0.9, ge=0.0, le=1.5, description="吐槽生成温度")
    max_tokens: int = Field(default=240, ge=64, le=1024, description="吐槽生成最大输出 Token 数")
    fallback_to_template: bool = Field(
        default=False,
        description="吐槽模型失败时是否退回极简模板直发（默认关闭，避免生硬刷屏）",
    )
    set_reply: bool = Field(default=True, description="发送火星吐槽时是否引用回复当前消息")
    sync_to_maisaka_history: bool = Field(
        default=True,
        description="是否将发出的火星吐槽同步写入 MaiSaka 近期对话历史",
    )
    group_cooldown_seconds: int = Field(
        default=180,
        ge=10,
        le=7200,
        description="同一个群两次火星吐槽之间的最短冷却秒数",
    )
    event_dedup_seconds: int = Field(
        default=0,
        ge=0,
        le=2592000,
        description="同一条历史原消息被触发吐槽后，多少秒内不再重复吐槽（0 表示同一条情报永久只出警一次，重启不丢失）",
    )
    followup_hold_seconds: float = Field(
        default=60.0,
        ge=0.0,
        le=300.0,
        description="纯图/带图/链接初步命中火星时，挂起等待同一发送者补发说明、提问或感慨的最长秒数（0 表示不挂起）",
    )
    observe_only: bool = Field(
        default=False,
        description="仅观察模式：执行完整检测与打分并记录日志/统计，但不在群里发言",
    )


class MarsDetectorConfig(PluginConfigBase):
    """火星检测插件根配置。"""

    plugin: PluginSection = Field(default_factory=PluginSection)
    scope: ScopeSection = Field(default_factory=ScopeSection)
    detection: DetectionSection = Field(default_factory=DetectionSection)
    decision: DecisionSection = Field(default_factory=DecisionSection)
    roast: RoastSection = Field(default_factory=RoastSection)
