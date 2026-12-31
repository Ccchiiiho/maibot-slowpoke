"""火星检测插件配置模型（纯 MaiBot 1.5 原生配置与中文 WebUI Schema，适合商店开箱即用）。"""

from __future__ import annotations

from typing import Any, Literal

from maibot_sdk import Field, PluginConfigBase

_SCOPE_MODE_CHOICES = ["whitelist", "all"]
_SCOPE_MODE_LABELS = {
    "whitelist": "白名单模式（仅开启的群生效）",
    "all": "全部群生效（黑名单/关闭可屏蔽）",
}
_SCOPE_MODE_DESCRIPTIONS = {
    "whitelist": "仅对白名单或群内发 /火星救援 开启 的群聊生效，适合按需启用。",
    "all": "对所有群聊默认生效，可通过黑名单或群内 /火星救援 关闭 单独停用。",
}

_DECISION_PROVIDER_CHOICES = ["gemini_decisions", "openrouter", "typesafe", "mai_decisions"]
_DECISION_PROVIDER_LABELS = {
    "gemini_decisions": "Google Gemini Decision 2（推荐）",
    "openrouter": "OpenRouter（Jev 等）",
    "typesafe": "TypeSafe Jev 官方",
    "mai_decisions": "Azure MAI Decision 1",
}
_DECISION_PROVIDER_DESCRIPTIONS = {
    "gemini_decisions": "默认官方端点 generativelanguage.googleapis.com，也可填自定义反代。",
    "openrouter": "通过 OpenRouter 调用 Decision 模型（默认 typesafe/jev-1.16）。",
    "typesafe": "直连 TypeSafe SystemOne 端点（默认 jev-1.16.0）。",
    "mai_decisions": "直连 Azure AI Foundry Decisions 端点（默认 MAI-Decision-1）。",
}

_SELECT_CONFIGS: dict[str, dict[str, Any]] = {
    "mode": {
        "choices": _SCOPE_MODE_CHOICES,
        "labels": _SCOPE_MODE_LABELS,
        "descriptions": _SCOPE_MODE_DESCRIPTIONS,
    },
    "provider": {
        "choices": _DECISION_PROVIDER_CHOICES,
        "labels": _DECISION_PROVIDER_LABELS,
        "descriptions": _DECISION_PROVIDER_DESCRIPTIONS,
    },
}


def localize_config_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """补齐 WebUI 内联中文说明展示与枚举下拉选项文案。"""
    if not isinstance(schema, dict):
        return schema
    sections = schema.get("sections")
    if not isinstance(sections, dict):
        return schema

    for section in sections.values():
        if not isinstance(section, dict):
            continue
        fields = section.get("fields")
        if not isinstance(fields, dict):
            continue
        for name, field in fields.items():
            if not isinstance(field, dict):
                continue
            desc = str(field.get("description") or "").strip()
            if desc and not field.get("hint"):
                field["hint"] = desc
            field["x-description-display"] = "inline"
            select_spec = _SELECT_CONFIGS.get(name)
            if select_spec is not None:
                field["type"] = "select"
                field["ui_type"] = "select"
                field["choices"] = list(select_spec["choices"])
                field["options"] = list(select_spec["choices"])
                field["x-option-labels"] = dict(select_spec["labels"])
                if "descriptions" in select_spec:
                    field["x-option-descriptions"] = dict(select_spec["descriptions"])
    return schema


class PluginSection(PluginConfigBase):
    """插件总开关与配置版本。"""

    __ui_label__ = "基础开关"
    __ui_icon__ = "power"
    __ui_order__ = 0

    enabled: bool = Field(
        default=True,
        description="总开关。关闭后停止所有火星检测、索引入库与吐槽提醒。",
        json_schema_extra={"label": "启用火星救援", "x-widget": "switch", "order": 0},
    )
    config_version: str = Field(
        default="1.0.0",
        description="配置结构版本，升级插件时用于迁移，请勿手动修改。",
        json_schema_extra={"label": "配置版本", "disabled": True, "hidden": True, "order": 1},
    )


class ScopeSection(PluginConfigBase):
    """生效群聊范围、黑白名单与静默频率联动。"""

    __ui_label__ = "生效范围"
    __ui_icon__ = "users"
    __ui_order__ = 1

    mode: Literal["whitelist", "all"] = Field(
        default="whitelist",
        description="whitelist=仅白名单群生效（可用 /火星救援 开启 添加）；all=全部群生效（可用 /火星救援 关闭 屏蔽）。",
        json_schema_extra={"label": "群聊生效模式", "order": 0},
    )
    whitelist_groups: list[str] = Field(
        default_factory=list,
        description="白名单群号列表（与群内 /火星救援 开启 运行时记录合并生效）。",
        json_schema_extra={"label": "白名单群号", "placeholder": "输入群号后回车添加", "order": 1},
    )
    blacklist_groups: list[str] = Field(
        default_factory=list,
        description="黑名单群号列表（优先级高于白名单与群内开启命令）。",
        json_schema_extra={"label": "黑名单群号", "placeholder": "输入需屏蔽的群号", "order": 2},
    )
    respect_zero_frequency: bool = Field(
        default=False,
        description="当该群 MaiBot 发言频率倍率（frequency_adjust）为 0 或频率接口异常时，同步静默火星吐槽。",
        json_schema_extra={"label": "频率为 0 时静默吐槽", "x-widget": "switch", "order": 3},
    )


class DetectionSection(PluginConfigBase):
    """L0 硬特征、合并转发搬屎检测、L1 向量粗召回与公开旧闻核查参数。"""

    __ui_label__ = "检测与召回"
    __ui_icon__ = "radar"
    __ui_order__ = 2

    verification_enabled: bool = Field(
        default=True,
        description="识别「才知道 / 原来 / 居然」等后知后觉的公开事件提问，由 Planner 自主选用工具核实。",
        json_schema_extra={"label": "启用公开事件核查", "x-widget": "switch", "order": 0},
    )
    verification_prompt: str = Field(
        default="结合本轮群聊辨认所指事件，自主选择当前可用的检索工具核实。优先查原始公告或有明确日期的可靠报道，区分首次公布、后续进展和实际发生日期。确有旧消息时自然回应，附可核实的时间或出处，不挖苦。",
        description="注入给 Planner 及静默联网旁路的公开事件核查指引（无需填写工具名）。",
        json_schema_extra={
            "label": "公开事件核查指引",
            "placeholder": "填写核查侧重点、来源偏好与提醒语气",
            "order": 1,
        },
    )
    verification_min_days: int = Field(
        default=7,
        ge=1,
        le=3650,
        description="公开证据至少早于当前消息多少天，才认定为值得提醒的旧闻。",
        json_schema_extra={"label": "公开旧闻最小天数", "order": 2},
    )
    verification_proactive: bool = Field(
        default=True,
        description="非静默群中若 Planner 未在 4 秒内接手提问，允许主动触发一次核查任务。",
        json_schema_extra={"label": "未规划时主动核查", "x-widget": "switch", "order": 3},
    )
    verification_web_fallback: bool = Field(
        default=True,
        description="静默群允许调用宿主官方联网搜索核对带日期的原文证据；未配置联网或证据不足则跳过。",
        json_schema_extra={"label": "静默群联网旁路核查", "x-widget": "switch", "order": 4},
    )
    min_age_minutes: float = Field(
        default=30.0,
        ge=1.0,
        le=1440.0,
        description="与群内历史原消息至少间隔多少分钟才算火星（避免同一轮讨论误报；重复搬屎不受此限）。",
        json_schema_extra={"label": "火星最小间隔（分钟）", "order": 5},
    )
    phash_min_age_minutes: float = Field(
        default=60.0,
        ge=0.0,
        description="严格 dHash 感知哈希匹配的最小间隔（分钟），设为 0 则沿用通用最小间隔。",
        json_schema_extra={"label": "严格 dHash 最小间隔（分钟）", "order": 6},
    )
    max_age_days: float = Field(
        default=14.0,
        ge=1.0,
        le=90.0,
        description="最多回看多少天内的同群历史记录。",
        json_schema_extra={"label": "历史回看天数", "order": 7},
    )
    max_records_per_session: int = Field(
        default=3000,
        ge=100,
        le=20000,
        description="单个群聊本地 SQLite 索引最多保留的记录条数上限。",
        json_schema_extra={"label": "单群最大索引条数", "order": 8},
    )
    ignore_same_sender_hours: float = Field(
        default=2.0,
        ge=0.0,
        le=168.0,
        description="同一群友多少小时内重发自己发过的内容不判火星（0 表示不豁免本人重发）。",
        json_schema_extra={"label": "同发送者豁免时长（小时）", "order": 9},
    )
    enable_url_match: bool = Field(
        default=True,
        description="启用规范化 URL / B 站 BV 与 av 号 / X 推文 ID / 知乎问答查重（含图转文内链接）。",
        json_schema_extra={"label": "启用链接精确查重", "x-widget": "switch", "order": 10},
    )
    enable_exact_hash_match: bool = Field(
        default=True,
        description="启用同群图片 SHA-256 精确查重（多图消息要求整组匹配，避免旧图配新图误报）。",
        json_schema_extra={"label": "启用原图 SHA-256 查重", "x-widget": "switch", "order": 11},
    )
    enable_phash_match: bool = Field(
        default=True,
        description="启用同群图片 64 位感知哈希（dHash）查重，自动过滤纯色/低信息量图并要求多图整组匹配。",
        json_schema_extra={"label": "启用相似图 dHash 查重", "x-widget": "switch", "order": 12},
    )
    enable_forward_match: bool = Field(
        default=True,
        description="启用 QQ 合并转发聊天记录递归解析、指纹入库与高重合度/套娃查重。",
        json_schema_extra={"label": "启用合并转发聊天记录查重", "x-widget": "switch", "order": 13},
    )
    enable_forward_shitpost_check: bool = Field(
        default=True,
        description="合并转发命中群内已有聊天记录或既有事实时，调用 Decision 判定是否在搬屎；确认搬屎将跳过最小间隔与挂起立刻出警。",
        json_schema_extra={"label": "启用合并转发搬屎检测", "x-widget": "switch", "order": 14},
    )
    phash_strict_distance: int = Field(
        default=4,
        ge=0,
        le=16,
        description="dHash 汉明距离 ≤ 该值直接判为高度一致旧图（无需再走边缘复核）。",
        json_schema_extra={"label": "dHash 严格匹配阈值", "order": 15},
    )
    phash_review_distance: int = Field(
        default=10,
        ge=0,
        le=20,
        description="dHash 汉明距离介于严格阈值与该值之间时，送交 Decision 复核确认。",
        json_schema_extra={"label": "dHash 边缘复核阈值", "order": 16},
    )
    enable_vector_match: bool = Field(
        default=True,
        description="启用纯文本、合并转发与宿主图转文 Embedding 语义向量粗召回（支持跨模态撞车）。",
        json_schema_extra={"label": "启用语义向量粗召回", "x-widget": "switch", "order": 17},
    )
    embedding_task: str = Field(
        default="embedding",
        description="调用 MaiBot 宿主的嵌入模型任务名（默认 embedding）。",
        json_schema_extra={"label": "宿主嵌入任务名", "placeholder": "embedding", "order": 18},
    )
    vector_threshold: float = Field(
        default=0.66,
        ge=0.50,
        le=0.98,
        description="同语种普通消息的向量余弦相似度最低门槛，达到后送交 Decision 精判。",
        json_schema_extra={"label": "同语种向量召回阈值", "order": 19},
    )
    cross_lang_vector_threshold: float = Field(
        default=0.52,
        ge=0.35,
        le=0.90,
        description="跨语种（如日/英原文 ↔ 中文搬运）时的向量粗召回门槛；设为 ≥ 同语种阈值表示不放宽。",
        json_schema_extra={"label": "跨语种向量召回阈值", "order": 20},
    )
    vector_top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="每次向量粗召回最多送入 Decision 精判的历史候选条数。",
        json_schema_extra={"label": "向量召回候选数（Top-K）", "order": 21},
    )
    min_text_length: int = Field(
        default=12,
        ge=4,
        le=100,
        description="纯文本消息进入向量检索的最小有效字数（含链接、图片或公告强词的消息不受此限）。",
        json_schema_extra={"label": "纯文本入库最短字数", "order": 22},
    )
    min_image_description_length: int = Field(
        default=15,
        ge=4,
        le=200,
        description="宿主 VLM 图转文描述进入文本向量检索的最短字数。",
        json_schema_extra={"label": "图转文入库最短字数", "order": 23},
    )
    image_wait_seconds: float = Field(
        default=15.0,
        ge=0.0,
        le=120.0,
        description="新图实时等待宿主原生 VLM 描述的最长秒数（超窗自动转后台懒补录；L0 哈希查重 0ms 不等）。",
        json_schema_extra={"label": "新图识图等待上限（秒）", "order": 24},
    )
    skip_vector_image_categories: list[str] = Field(
        default_factory=lambda: ["插图", "COS", "壁纸", "梗图", "照片", "动画", "不确定"],
        description="若宿主图转文带【分类】标签且命中本列表，则跳过文本向量召回（仅保留哈希查重；含公告词会自动放行）。",
        json_schema_extra={"label": "跳过向量召回的图片分类", "placeholder": "如 插图 / 壁纸 / COS", "order": 25},
    )
    extra_announcement_keywords: list[str] = Field(
        default_factory=list,
        description="可选：追加自定义资讯/公告关键词，命中时放行配图与短公告入向量并适度放宽召回。",
        json_schema_extra={"label": "自定义公告关键词", "placeholder": "输入关键词后回车添加", "order": 26},
    )


class DecisionSection(PluginConfigBase):
    """L2 Decision 精判模型接入（支持 Gemini Decision 2 / OpenRouter / TypeSafe Jev / MAI Decision 1）。"""

    __ui_label__ = "Decision 精判"
    __ui_icon__ = "brain"
    __ui_order__ = 3

    enabled: bool = Field(
        default=True,
        description="启用 Decision 模型对疑似火星、追话意图、公开旧闻及合并转发搬屎进行精准判定。",
        json_schema_extra={"label": "启用 Decision 精判", "x-widget": "switch", "order": 0},
    )
    provider: Literal["gemini_decisions", "openrouter", "typesafe", "mai_decisions"] = Field(
        default="gemini_decisions",
        description="选择 Decision 精判服务商，留空下方端点时自动匹配所选服务商的官方地址。",
        json_schema_extra={"label": "Decision 服务商", "order": 1},
    )
    api_base: str = Field(
        default="",
        description="自定义 Decision API 端点 URL；留空自动使用所选服务商的官方端点。",
        json_schema_extra={
            "label": "自定义 API 端点",
            "placeholder": "留空使用官方默认端点",
            "order": 2,
        },
    )
    api_key: str = Field(
        default="",
        description="支持直填 API Key 或填 env:环境变量名；留空自动读取服务商对应环境变量或自定义反代内置 Key。",
        json_schema_extra={
            "label": "API Key",
            "placeholder": "直填密钥或 env:GEMINI_API_KEY",
            "order": 3,
        },
    )
    model: str = Field(
        default="gemini-decision-2",
        description="Decision 模型名称（如 gemini-decision-2 / typesafe/jev-1.16 / MAI-Decision-1）。",
        json_schema_extra={"label": "精判模型名称", "placeholder": "gemini-decision-2", "order": 4},
    )
    proxy_url: str = Field(
        default="inherit",
        description="HTTP 代理设置：填 inherit 继承系统环境变量，留空直连，或填具体代理地址（如 http://127.0.0.1:7897）。",
        json_schema_extra={"label": "网络代理设置", "placeholder": "inherit / 留空直连 / http://127.0.0.1:7897", "order": 5},
    )
    timeout_ms: int = Field(
        default=6000,
        ge=500,
        le=15000,
        description="单次 Decision 请求超时时间（毫秒）；使用海外或反代节点建议设 6000~10000。",
        json_schema_extra={"label": "单次请求超时（毫秒）", "order": 6},
    )
    min_confidence: float = Field(
        default=0.80,
        ge=0.50,
        le=0.99,
        description="确认火星、公开核查与重复搬屎所需的最低校准概率门槛（越高越保守）。",
        json_schema_extra={"label": "最低置信度阈值", "order": 7},
    )
    verify_deterministic_hits: bool = Field(
        default=False,
        description="开启后，URL / 原图哈希 / 严格 dHash 命中也必须经过 Decision 复核（客户端不可用时严格静默不发）。",
        json_schema_extra={"label": "强制精判硬特征命中", "x-widget": "switch", "order": 8},
    )


class RoastSection(PluginConfigBase):
    """L3 人设吐槽生成、追话挂起窗口、防扰民冷却与去重控制。"""

    __ui_label__ = "人设吐槽与防扰民"
    __ui_icon__ = "message-square"
    __ui_order__ = 4

    planner_first: bool = Field(
        default=True,
        description="优先把火星事实注入主 Planner/Replyer 自然回复，主回复静默、未触发或失败时再由轻量模型兜底。",
        json_schema_extra={"label": "优先交给主回复", "x-widget": "switch", "order": 0},
    )
    model_name: str = Field(
        default="",
        description="可选：指定旁路吐槽使用的具体模型名（须已在模型目录中定义）；留空则使用下方宿主任务名。",
        json_schema_extra={"label": "指定吐槽模型名", "placeholder": "留空跟随下方模型任务名", "order": 1},
    )
    task_name: str = Field(
        default="fast_model",
        description="当指定模型名留空时调用的 MaiBot 模型任务名（默认 fast_model，不占用主 Replyer）。",
        json_schema_extra={"label": "吐槽模型任务名", "placeholder": "fast_model", "order": 2},
    )
    temperature: float = Field(
        default=0.9,
        ge=0.0,
        le=1.5,
        description="旁路吐槽生成的采样温度（越高越活泼，越低越稳重）。",
        json_schema_extra={"label": "吐槽生成温度", "order": 3},
    )
    max_tokens: int = Field(
        default=240,
        ge=64,
        le=1024,
        description="单条旁路火星吐槽的最大输出 Token 上限。",
        json_schema_extra={"label": "吐槽最大输出 Token", "order": 4},
    )
    fallback_to_template: bool = Field(
        default=False,
        description="吐槽模型调用失败或返回空文本时，是否退回极简固定模板直发（默认关闭以防生硬刷屏）。",
        json_schema_extra={"label": "模型失败时回退模板", "x-widget": "switch", "order": 5},
    )
    set_reply: bool = Field(
        default=True,
        description="发送旁路火星吐槽时是否引用回复触发火星的原消息。",
        json_schema_extra={"label": "引用回复原消息", "x-widget": "switch", "order": 6},
    )
    sync_to_maisaka_history: bool = Field(
        default=True,
        description="是否将发出的旁路火星吐槽同步写入 MaiSaka 近期对话历史，便于后续接话。",
        json_schema_extra={"label": "同步写入主对话历史", "x-widget": "switch", "order": 7},
    )
    group_cooldown_seconds: int = Field(
        default=180,
        ge=10,
        le=7200,
        description="同一个群两次火星吐槽之间的最短冷却间隔（秒）。",
        json_schema_extra={"label": "同群吐槽冷却（秒）", "order": 8},
    )
    event_dedup_seconds: int = Field(
        default=0,
        ge=0,
        le=2592000,
        description="同一条历史原消息被触发吐槽后，多少秒内不再重复出警（0 表示同一条情报永久只出警一次，持久化落库重启不丢）。",
        json_schema_extra={"label": "同事件去重（秒，0=永久一次）", "order": 9},
    )
    followup_hold_seconds: float = Field(
        default=60.0,
        ge=0.0,
        le=300.0,
        description="裸图、裸链或语气词配图命中火星后，挂起等待同一发送者补发提问或感慨的最长秒数（0 关闭挂起；重复搬屎自动跳过）。",
        json_schema_extra={"label": "裸图/链接追话挂起（秒）", "order": 10},
    )
    observe_only: bool = Field(
        default=False,
        description="仅观察模式：完整执行检测、打分并记录日志与统计，但不在群里发言（去重记录与正式模式隔离）。",
        json_schema_extra={"label": "仅观察模式（只记不发）", "x-widget": "switch", "order": 11},
    )


class MarsDetectorConfig(PluginConfigBase):
    """火星检测插件根配置。"""

    plugin: PluginSection = Field(default_factory=PluginSection)
    scope: ScopeSection = Field(default_factory=ScopeSection)
    detection: DetectionSection = Field(default_factory=DetectionSection)
    decision: DecisionSection = Field(default_factory=DecisionSection)
    roast: RoastSection = Field(default_factory=RoastSection)
