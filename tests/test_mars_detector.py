"""mars_detector 纯原生离线回归测试（零自研插件依赖，仅使用官方 MaiBot SDK 能力契约）。"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any
import unittest

import httpx
from PIL import Image

PLUGIN_DIR = Path(__file__).resolve().parents[1]
_PKG_NAME = "_slowpoke_test_pkg"
if _PKG_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _PKG_NAME,
        PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_PKG_NAME] = _mod
    _spec.loader.exec_module(_mod)

from _slowpoke_test_pkg.config import MarsDetectorConfig  # noqa: E402
from _slowpoke_test_pkg.decision_client import (  # noqa: E402
    MarsDecisionClient,
    is_custom_gemini_proxy,
    parse_mars_response,
    resolve_endpoint,
)
from _slowpoke_test_pkg.features import (  # noqa: E402
    build_display_summary,
    build_semantic_index_text,
    detect_script_profile,
    extract_normalized_urls,
    hamming_distance_hex,
    has_announcement_keyword,
    is_cross_language_pair,
    is_mars_command,
    looks_like_command,
    normalize_url,
    strip_ui_chrome_for_embedding,
)
from _slowpoke_test_pkg.image_reader import (  # noqa: E402
    NativeImageReader,
    compute_dhash_from_bytes,
    parse_category_and_body,
)
from _slowpoke_test_pkg.plugin import MarsDetectorPlugin  # noqa: E402
from _slowpoke_test_pkg.store import MarsStore  # noqa: E402


def _make_png_bytes(variant: str = "grad") -> bytes:
    img = Image.new("RGB", (180, 120))
    px = img.load()
    if variant == "grad":
        for y in range(120):
            for x in range(180):
                val = int((x * 255) / 180) if y < 60 else int(((180 - x) * 255) / 180)
                px[x, y] = (val, (val + y) % 256, 255 - val)
    elif variant == "checker":
        for y in range(120):
            for x in range(180):
                px[x, y] = (255 if (x // 20 + y // 20) % 2 == 0 else 0, 120, 40)
    else:
        for y in range(120):
            for x in range(180):
                px[x, y] = (40, int((y * 255) / 120), 200 if x > 90 else 30)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _recompress_jpeg_bytes(png_bytes: bytes) -> bytes:
    with Image.open(BytesIO(png_bytes)) as img:
        buf = BytesIO()
        img.resize((120, 80)).save(buf, format="JPEG", quality=45)
        return buf.getvalue()


class _FakeLogger:
    def __init__(self) -> None:
        self.logs: list[tuple[str, str]] = []

    def debug(self, msg: str, *args: Any) -> None:
        self.logs.append(("debug", msg % args if args else msg))

    def info(self, msg: str, *args: Any) -> None:
        self.logs.append(("info", msg % args if args else msg))

    def warning(self, msg: str, *args: Any) -> None:
        self.logs.append(("warning", msg % args if args else msg))


class _FakeNativeCtx:
    """仅模拟 MaiBot 1.5 官方 SDK 能力（database.get / llm / personality / config / send / frequency）。"""

    def __init__(
        self,
        data_dir: Path,
        *,
        image_rows: dict[str, dict[str, Any]] | None = None,
        image_bytes: dict[str, bytes] | None = None,
        frequency_adjust: dict[str, float] | None = None,
        embeddings: dict[str, list[float]] | None = None,
        roast_reply: str = "火星救援来啦，2小时前张三早就发过这条了喵！",
        persona: dict[str, Any] | None = None,
        hybrid_succeeds: bool = True,
    ) -> None:
        self.paths = SimpleNamespace(data_dir=data_dir, runtime_dir=data_dir)
        self.logger = _FakeLogger()
        self.image_rows = image_rows or {}
        self.image_bytes = image_bytes or {}
        self.frequency_adjust = frequency_adjust or {}
        self.embeddings = embeddings or {}
        self.roast_reply = roast_reply
        self.hybrid_succeeds = hybrid_succeeds
        self.persona = persona or {
            "name": "双子娘",
            "personality": "18岁猫娘双子娘，聪明嘴毒爱看乐子",
            "reply_style": "QQ群友随手打字，带喵口癖",
        }
        self.sent_messages: list[dict[str, Any]] = []
        self.sent_hybrids: list[dict[str, Any]] = []
        self.llm_generate_calls: list[dict[str, Any]] = []
        self.llm_embed_calls: list[dict[str, Any]] = []
        self.db_get_calls: list[dict[str, Any]] = []
        self.cap_calls: list[tuple[str, dict[str, Any]]] = []

        self.config = SimpleNamespace(get=self._config_get)
        self.personality = SimpleNamespace(get_current=self._personality_get_current)
        self.llm = SimpleNamespace(embed=self._llm_embed, generate=self._llm_generate)
        self.send = SimpleNamespace(text=self._send_text, hybrid=self._send_hybrid)
        self.db = SimpleNamespace(get=self._db_get)
        self.frequency = SimpleNamespace(get_adjust=self._freq_get_adjust)

    async def call_capability(self, capability: str, **kwargs: Any) -> Any:
        self.cap_calls.append((capability, dict(kwargs)))
        if capability == "image.get_by_hash":
            h = str(kwargs.get("hash") or "").lower()
            raw = self.image_bytes.get(h)
            if raw is None:
                return {"success": True, "image": None}
            return {
                "success": True,
                "image": {
                    "hash": h,
                    "description": "",
                    "relative_path": f"data/images/{h}.png",
                    "base64": base64.b64encode(raw).decode("ascii"),
                },
            }
        return {"success": False, "error": f"unsupported capability: {capability}"}

    async def _config_get(self, key: str, default: Any = None) -> Any:
        if key == "bot.nickname":
            return "洁米氖"
        if key == "bot.qq_account":
            return "test-bot"
        return default

    async def _personality_get_current(self) -> dict[str, Any]:
        return {"success": True, "result": dict(self.persona)}

    async def _db_get(self, model_name: str, filters: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        self.db_get_calls.append({"model_name": model_name, "filters": dict(filters)})
        if model_name == "Images":
            h = str(filters.get("image_hash") or "").lower()
            row = self.image_rows.get(h)
            if row is not None:
                return {"success": True, "data": dict(row)}
        return {"success": True, "data": None}

    async def _freq_get_adjust(self, chat_id: str) -> float:
        return float(self.frequency_adjust.get(chat_id, 1.0))

    async def _llm_embed(self, text: str, task_name: str = "embedding", **_kwargs: Any) -> dict[str, Any]:
        self.llm_embed_calls.append({"text": text, "task_name": task_name})
        for needle, vec in self.embeddings.items():
            if needle in text:
                return {"success": True, "embedding": list(vec), "model_name": "bge-m3"}
        return {"success": True, "embedding": [0.0, 0.0, 0.0, 1.0], "model_name": "bge-m3"}

    async def _llm_generate(self, prompt: Any, **kwargs: Any) -> dict[str, Any]:
        self.llm_generate_calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        return {
            "success": True,
            "response": self.roast_reply,
            "model": kwargs.get("model_name") or kwargs.get("task_name") or "",
        }

    async def _send_text(self, text: str, stream_id: str, **kwargs: Any) -> bool:
        # 模拟 MaiBot 1.5 宿主 SendService 限制：send.text 传入 set_reply=True 必然失败
        if kwargs.get("set_reply"):
            return False
        self.sent_messages.append({"text": text, "stream_id": stream_id, "kwargs": dict(kwargs)})
        return True

    async def _send_hybrid(self, segments: list[dict[str, Any]], stream_id: str, **kwargs: Any) -> bool:
        self.sent_hybrids.append({"segments": list(segments), "stream_id": stream_id, "kwargs": dict(kwargs)})
        return bool(self.hybrid_succeeds)


def _make_group_msg(
    *,
    session_id: str = "s_group_1",
    group_id: str = "10001",
    message_id: str = "m1",
    sender_id: str = "u1",
    sender_name: str = "张三",
    timestamp: float = 1_700_000_000.0,
    text: str = "",
    image_items: list[dict[str, Any]] | None = None,
    forward_nodes: list[dict[str, Any]] | None = None,
    emoji_only: bool = False,
) -> dict[str, Any]:
    raw: list[dict[str, Any]] = []
    if text:
        raw.append({"type": "text", "data": text})
    for img in image_items or []:
        raw.append({"type": "image", **img})
    if forward_nodes is not None:
        raw.append({"type": "forward", "data": forward_nodes})
    if emoji_only:
        raw = [{"type": "emoji", "data": "emoji_placeholder"}]
    return {
        "session_id": session_id,
        "group_id": group_id,
        "message_id": message_id,
        "sender_id": sender_id,
        "sender_name": sender_name,
        "timestamp": timestamp,
        "raw_message": raw,
        "processed_plain_text": text,
    }


def _make_mock_decision_client(
    *,
    choice: str = "same_news_or_meme",
    prob: float = 0.91,
    best_candidate: str = "c1",
    status_code: int = 200,
    captured: list[dict[str, Any]] | None = None,
    intent_choice: str | None = None,
    intent_router: Any = None,
    matched_event_router: Any = None,
    mars_router: Any = None,
    shitpost_choice: str | None = None,
    shitpost_router: Any = None,
) -> MarsDecisionClient:
    mars_opts = (
        "same_news_or_meme",
        "same_event_new_update",
        "same_topic_discussion",
        "callback_or_quote",
        "unrelated",
    )
    rest = (1.0 - prob) / 4.0
    probs = {k: rest for k in mars_opts}
    probs[choice] = prob
    intent_opts = ("verify", "recent_followup", "new_update", "other_skip")

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        import json
        parsed_body = json.loads(body)
        if captured is not None:
            captured.append({"url": str(request.url), "headers": dict(request.headers), "body": parsed_body})
        if status_code != 200:
            return httpx.Response(status_code, json={"error": "rate_limited"})
        if "intent" in parsed_body["questions"]:
            if callable(intent_router):
                i_choice, i_prob = intent_router(json.loads(parsed_body["input"]))
            elif intent_choice is not None:
                i_choice, i_prob = intent_choice, prob
            elif prob > 0.5:
                i_choice, i_prob = "verify", prob
            else:
                i_choice, i_prob = "other_skip", 1.0 - prob
            i_rest = (1.0 - i_prob) / 3.0
            i_probs = {k: i_rest for k in intent_opts}
            i_probs[i_choice] = i_prob
            intent_answers: dict[str, Any] = {
                "intent": {"type": "choice", "choice": i_choice, "probabilities": i_probs},
            }
            if "matched_event" in parsed_body["questions"] and callable(matched_event_router):
                me_choice = matched_event_router(json.loads(parsed_body["input"]))
                if me_choice:
                    intent_answers["matched_event"] = {
                        "type": "choice",
                        "choice": me_choice,
                        "probabilities": {me_choice: 0.9},
                    }
            return httpx.Response(200, json={"answers": intent_answers})
        if "shitpost" in parsed_body["questions"] and "mars" not in parsed_body["questions"]:
            if callable(shitpost_router):
                s_choice, s_prob = shitpost_router(json.loads(parsed_body["input"]))
            elif shitpost_choice is not None:
                s_choice, s_prob = shitpost_choice, prob
            else:
                s_choice, s_prob = "normal_share", 0.90
            s_other = "normal_share" if s_choice == "shitpost" else "shitpost"
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "shitpost": {
                            "type": "choice",
                            "choice": s_choice,
                            "probabilities": {s_choice: s_prob, s_other: max(0.0, 1.0 - s_prob)},
                        }
                    }
                },
            )
        m_choice, m_probs = choice, probs
        if callable(mars_router):
            m_choice, m_prob = mars_router(json.loads(parsed_body["input"]))
            m_rest = (1.0 - m_prob) / 4.0
            m_probs = {k: m_rest for k in mars_opts}
            m_probs[m_choice] = m_prob
        answers: dict[str, Any] = {
            "mars": {"type": "choice", "choice": m_choice, "probabilities": m_probs}
        }
        if '"best_candidate"' in body:
            answers["best_candidate"] = {
                "type": "choice",
                "choice": best_candidate,
                "probabilities": {best_candidate: 0.9},
            }
        if "shitpost" in parsed_body["questions"]:
            if callable(shitpost_router):
                s_choice, s_prob = shitpost_router(json.loads(parsed_body["input"]))
            elif shitpost_choice is not None:
                s_choice, s_prob = shitpost_choice, prob
            else:
                s_choice, s_prob = "normal_share", 0.90
            s_other = "normal_share" if s_choice == "shitpost" else "shitpost"
            answers["shitpost"] = {
                "type": "choice",
                "choice": s_choice,
                "probabilities": {s_choice: s_prob, s_other: max(0.0, 1.0 - s_prob)},
            }
        return httpx.Response(200, json={"answers": answers})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return MarsDecisionClient(
        provider="gemini_decisions",
        api_base="https://generativelanguage.googleapis.com/v1beta/decisions",
        api_key="test-key",
        model="gemini-decision-2",
        http_client=http,
    )


class TestStandaloneFeaturesAndManifest(unittest.TestCase):
    def test_manifest_uses_only_official_maibot_capabilities(self) -> None:
        import json

        manifest = json.loads(
            (Path(__file__).resolve().parents[1] / "_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["id"], "chiho.slowpoke")
        self.assertEqual(manifest["name"], "火星救援")
        self.assertIn("maibot-slowpoke", manifest["urls"]["repository"])
        self.assertEqual(manifest["host_application"]["min_version"], "1.4.0")
        self.assertEqual(manifest["host_application"]["max_version"], "1.5.99")
        self.assertFalse(
            any(p in ("99", "999") for p in manifest["host_application"]["max_version"].split(".")[:2])
        )
        self.assertEqual(manifest["sdk"]["min_version"], "2.20.0")
        self.assertEqual(manifest["display"]["icon"]["type"], "local")
        icon_path = Path(__file__).resolve().parents[1] / manifest["display"]["icon"]["value"]
        self.assertTrue(icon_path.is_file())
        caps = set(manifest["capabilities"])
        self.assertNotIn("api.call", caps)
        self.assertTrue({"web.search", "maisaka.proactive.trigger"} <= caps)
        self.assertNotIn("message.get_by_time_in_chat", caps)
        self.assertTrue(
            {"database.get", "image.get_by_hash", "llm.embed", "llm.generate", "personality.get_current", "send.text"}
            <= caps
        )
        dep_names = {d["name"] for d in manifest.get("dependencies", [])}
        self.assertTrue({"pillow", "httpx"} <= dep_names)

    def test_url_normalization(self) -> None:
        self.assertEqual(
            normalize_url("https://www.bilibili.com/video/BV1ab411c7mD/?spm_id_from=333.999&vd_source=xyz"),
            "bili:BV1ab411c7mD",
        )
        self.assertEqual(
            normalize_url("https://fxtwitter.com/animenews/status/1899123456789012345?s=20&t=abc"),
            "x:1899123456789012345",
        )
        urls = extract_normalized_urls("看这个 BV1ab411c7mD 还有 https://example.com/news/1?utm_source=qq&id=42")
        self.assertIn("bili:BV1ab411c7mD", urls)
        self.assertIn("https://example.com/news/1?id=42", urls)
        # 业务查询参数（page / post_id / pid / product_id）不得被追踪前缀误删
        self.assertNotEqual(
            normalize_url("https://example.com/forum?page=1&from=qq"),
            normalize_url("https://example.com/forum?page=2&from=wechat"),
        )
        self.assertEqual(
            normalize_url("https://example.com/item?post_id=101&pid=9&utm_campaign=x&mid=123"),
            "https://example.com/item?pid=9&post_id=101",
        )
        # B站 b23.tv 分享短链的每次转发参数 bbid / ts / share_* 应剥离一致
        self.assertEqual(
            normalize_url("https://b23.tv/mC5Efqt?share_medium=android&share_source=qq&bbid=AAA&ts=111"),
            normalize_url("https://b23.tv/mC5Efqt?share_medium=iphone&share_source=wechat&bbid=BBB&ts=222"),
        )

    def test_ui_chrome_stripping_and_long_screenshot_retention(self) -> None:
        cfg = MarsDetectorConfig()
        self.assertEqual(cfg.detection.vector_threshold, 0.66)
        self.assertIn("动画", cfg.detection.skip_vector_image_categories)

        bili_shot = (
            "手机竖屏截图，顶部为安卓状态栏（左侧时间03:55及若干应用图标，右侧VPN、信号、电量29%）。"
            "主体为哔哩哔哩（bilibili）动态网页/客户端界面：左上角关闭“×”、右上角“···”菜单，标题栏显示“某UP的动态”；"
            "下方有粉色bilibili logo、搜索与用户图标、粉色“下载App”按钮。\n\n"
            "正文区为用户“如纸苍白__”（左侧灰白长发女性头像，右侧粉色“+关注”按钮）发布的一则文字动态，"
            "内容为介绍一位动画界嘉宾“今村亮”的采访/搜集提问：称本月第三次搜集提问的嘉宾来自动画界，即“今村亮”；"
            "作为前SHAFT主力原画师参与过《向阳素描》《魔法少女小圆》《物语》系列，"
            "并在Studio Bind与藤井慎吾共同创作《别当欧尼酱了！》，本季度《学生会也有洞！》亦由其担任角色设计。\n\n"
            "底部为系统导航横条。整体为纯文字动态页面，无独立插画主体。"
        )
        cleaned = strip_ui_chrome_for_embedding(bili_shot)
        self.assertNotIn("电量29%", cleaned)
        self.assertNotIn("下载App", cleaned)
        self.assertNotIn("系统导航横条", cleaned)
        self.assertIn("今村亮", cleaned)
        self.assertIn("学生会也有洞", cleaned)

        sem = build_semantic_index_text("", [{"category": "截图", "body_description": bili_shot}], cfg.detection.skip_vector_image_categories)
        self.assertIn("今村亮", sem)
        self.assertIn("别当欧尼酱了", sem)
        self.assertNotIn("电量29%", sem)

        summary = build_display_summary("", [{"category": "截图", "body_description": bili_shot}], [])
        self.assertIn("今村亮", summary)
        self.assertIn("学生会也有洞", summary)
        self.assertNotIn("电量29%", summary)

        # 【动画】单帧画面描述跳过向量索引，避免稀释分享卡片正文
        s_anim = build_semantic_index_text(
            "",
            [{"category": "动画", "body_description": "画面为动画风格人物帧，整体覆红色滤镜并带颗粒噪点，小女孩张嘴大哭"}],
            cfg.detection.skip_vector_image_categories,
        )
        self.assertEqual(s_anim, "")

    def test_cross_language_and_announcement_keyword_indexing(self) -> None:
        cfg = MarsDetectorConfig()
        self.assertEqual(detect_script_profile("TVアニメ『葬送のフリーレン』第2期放送決定！"), "ja")
        self.assertEqual(detect_script_profile("《葬送的芙莉莲》第二季官宣明年一月开播"), "zh")
        # 中文资讯中夹带少量日文人名/气泡假名（如 はいむらきよたか）仍应识别为中文，确保与纯日文官推构成跨语种对
        self.assertEqual(
            detect_script_profile(
                "电视动画《某科学的超电磁炮》公开第四季最新影像，定标题为《某科学的超电磁炮F》。"
                "原作：鎌池和馬＋冬川基；角色原案：はいむらきよたか；导演：长井龙雪；制作：J.C.STAFF；佐天泪子：伊藤かな恵。"
            ),
            "zh",
        )
        self.assertEqual(detect_script_profile("Season 2 anime adaptation officially announced for 2027"), "en")
        self.assertTrue(
            is_cross_language_pair(
                "TVアニメ『葬送のフリーレン』第2期放送決定！",
                "《葬送的芙莉莲》第二季官宣明年一月开播",
            )
        )
        self.assertFalse(
            is_cross_language_pair(
                "《葬送的芙莉莲》第二季定档",
                "《葬送的芙莉莲》新视觉图公开",
            )
        )
        self.assertTrue(has_announcement_keyword("新作アニメ化決定！"))
        self.assertTrue(has_announcement_keyword("二期制作决定"))
        self.assertTrue(has_announcement_keyword("某手游大版本更新", extra_keywords=["大版本更新"]))
        self.assertFalse(has_announcement_keyword("https://example.com/season2/pv 哈哈不错"))

        # 命中公告关键词时：即使配图是【插图】主视觉海报，也连带文字与图转文一起入向量
        sem_poster = build_semantic_index_text(
            "アニメ化決定！",
            [{"category": "插图", "body_description": "动画化主视觉海报，少女立于星空之下，标题写着某轻小说2027年播出"}],
            cfg.detection.skip_vector_image_categories,
        )
        self.assertIn("动画化主视觉海报", sem_poster)
        self.assertIn("アニメ化決定", sem_poster)

        # 命中公告关键词的短纯文本（8字 < 12）也放行入向量
        sem_short = build_semantic_index_text("某作品二期动画化决定", [], cfg.detection.skip_vector_image_categories)
        self.assertEqual(sem_short, "某作品二期动画化决定")

    def test_command_matching_and_decision_endpoint_helpers(self) -> None:
        self.assertTrue(is_mars_command("/火星救援"))
        self.assertTrue(is_mars_command("火星救援"))
        self.assertTrue(is_mars_command("/火星救援 开启"))
        self.assertTrue(is_mars_command("/火星救援开启"))
        self.assertTrue(is_mars_command("@麦麦 火星救援 关闭"))
        self.assertFalse(is_mars_command("火星救援 哈哈哈这条昨天发过了"))
        self.assertFalse(looks_like_command("火星救援 哈哈哈这条昨天发过了"))
        self.assertFalse(is_mars_command("/火星开启"))
        self.assertEqual(build_display_summary("", [{"description": "", "body_description": ""}], []), "")

        self.assertEqual(MarsDetectorConfig().decision.api_base, "")
        self.assertEqual(resolve_endpoint("openrouter", "https://openrouter.ai/api/v1"), "https://openrouter.ai/api/v1/decisions")
        self.assertFalse(is_custom_gemini_proxy("https://generativelanguage.googleapis.com/v1beta/decisions"))
        self.assertTrue(is_custom_gemini_proxy("https://proxy.example.com/v1beta/decisions?ref=generativelanguage.googleapis.com"))

    def test_dhash_compression_invariance(self) -> None:
        p1 = _make_png_bytes("grad")
        p2 = _recompress_jpeg_bytes(p1)
        p3 = _make_png_bytes("checker")
        h1 = compute_dhash_from_bytes(p1)
        h2 = compute_dhash_from_bytes(p2)
        h3 = compute_dhash_from_bytes(p3)
        self.assertEqual(len(h1), 16)
        self.assertLessEqual(hamming_distance_hex(h1, h2), 4)
        self.assertGreater(hamming_distance_hex(h1, h3), 10)

    def test_semantic_text_supports_both_default_and_tagged_vlm(self) -> None:
        skip_cats = ["插图", "COS", "壁纸", "梗图", "照片", "不确定"]
        # 1. 标准 MaiBot 无标签 VLM 描述 -> 正常进入向量召回
        cat0, body0 = parse_category_and_body("一张公告截图，上面写着某动画第二季将于2027年4月正式播出。")
        self.assertEqual(cat0, "")
        s_default = build_semantic_index_text(
            "",
            [{"category": cat0, "body_description": body0}],
            skip_cats,
        )
        self.assertIn("2027年4月", s_default)

        # 2. 带【截图】标签 -> 正常进入向量召回
        cat1, body1 = parse_category_and_body("【截图】官方推特宣布某动画第二季定档2027年4月播出")
        self.assertEqual(cat1, "截图")
        s_screen = build_semantic_index_text(
            "",
            [{"category": cat1, "body_description": body1}],
            skip_cats,
        )
        self.assertIn("2027年4月", s_screen)

        # 3. 带【插图】标签 -> 命中 skip_categories，跳过文本向量防误报
        cat2, body2 = parse_category_and_body("【插图】蓝发少女在樱花树下微笑看向镜头")
        self.assertEqual(cat2, "插图")
        s_illust = build_semantic_index_text(
            "",
            [{"category": cat2, "body_description": body2}],
            skip_cats,
        )
        self.assertEqual(s_illust, "")

    def test_decision_four_providers_and_circuit_breaker(self) -> None:
        for provider, expected_header, expected_body_key in [
            ("gemini_decisions", "x-goog-api-key", "input"),
            ("mai_decisions", "api-key", "input"),
            ("openrouter", "Authorization", "state"),
            ("typesafe", "Authorization", "state"),
        ]:
            cli = MarsDecisionClient(provider=provider, api_key="test-key-xyz")
            headers, body = cli.build_request({"current": {}, "candidates": []}, ["c1", "c2"])
            self.assertIn(expected_header, headers)
            self.assertIn(expected_body_key, body)
            self.assertIn("mars", body["questions"])
            self.assertIn("best_candidate", body["questions"])
            asyncio.run(cli.close())

        parsed = parse_mars_response(
            {
                "answers": {
                    "mars": {
                        "type": "choice",
                        "choice": "same_news_or_meme",
                        "probabilities": {
                            "same_news_or_meme": 0.88,
                            "same_event_new_update": 0.05,
                            "same_topic_discussion": 0.03,
                            "callback_or_quote": 0.02,
                            "unrelated": 0.02,
                        },
                    },
                    "best_candidate": {"type": "choice", "choice": "c2", "probabilities": {"c1": 0.1, "c2": 0.9}},
                }
            },
            candidate_ids=["c1", "c2"],
        )
        self.assertTrue(parsed.is_mars(0.80))
        self.assertEqual(parsed.matched_candidate_id, "c2")

        async def _check_cb() -> None:
            cli = _make_mock_decision_client(status_code=429)
            try:
                res = await cli.judge({"current": {}, "candidates": []}, ["c1"])
                self.assertIsNone(res)
                self.assertTrue(cli.is_circuit_open())
            finally:
                await cli.close()

        asyncio.run(_check_cb())


class TestNativeMarsDetectorPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="mars_detector_test_")
        self._tmp = Path(self._tmp_dir.name)

    def tearDown(self) -> None:
        self._tmp_dir.cleanup()

    def _build_plugin(
        self,
        ctx: _FakeNativeCtx,
        cfg: MarsDetectorConfig | None = None,
        decision_client: MarsDecisionClient | None = None,
        *,
        disable_hold: bool = True,
    ) -> MarsDetectorPlugin:
        plugin = MarsDetectorPlugin()
        target_cfg = cfg or MarsDetectorConfig()
        if disable_hold:
            target_cfg.roast.followup_hold_seconds = 0.0
        plugin._fallback_cfg = target_cfg
        plugin._set_context(ctx)  # type: ignore[arg-type]
        plugin._decision_client = decision_client
        return plugin

    def test_pure_native_sdk_without_deferred_complete_images_api(self) -> None:
        from maibot_sdk.components import collect_components

        async def _run() -> None:
            first, second = "1" * 64, "2" * 64
            rows = {
                first: {"image_hash": first, "vlm_processed": True, "description": "【插图】角色立绘"},
                second: {"image_hash": second, "vlm_processed": True, "description": "【截图】活动公告"},
            }
            ctx = _FakeNativeCtx(self._tmp, image_rows=rows)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            plugin = self._build_plugin(ctx, cfg=cfg)
            try:
                api_names = {c["name"] for c in collect_components(plugin) if c["type"] == "API"}
                self.assertEqual(api_names, {"get_status"})
                self.assertNotIn("complete_images", api_names)

                # 两条原生图片消息直接走宿主 Images 表完成精确去重，无需任何跨插件补录协议；
                # 旧图 + 新图的多图组合不再被单图 SHA-256 误判，整组重发才会触发精确去重
                await plugin.on_receive_after_process(
                    message=_make_group_msg(message_id="m1", image_items=[{"hash": first}])
                )
                await asyncio.gather(*list(plugin._bg_tasks))
                await plugin.on_receive_after_process(
                    message=_make_group_msg(
                        message_id="m2",
                        sender_id="u2",
                        timestamp=1_700_007_200.0,
                        image_items=[{"hash": first}, {"hash": second}],
                    )
                )
                await asyncio.gather(*list(plugin._bg_tasks))
                self.assertEqual(plugin._stats["roasts_sent"], 0)
                await plugin.on_receive_after_process(
                    message=_make_group_msg(
                        message_id="m3",
                        sender_id="u3",
                        timestamp=1_700_014_400.0,
                        image_items=[{"hash": first}, {"hash": second}],
                    )
                )
                await asyncio.gather(*list(plugin._bg_tasks))
                self.assertEqual(plugin._stats["roasts_sent"], 1)
                hit = plugin._ensure_store().find_by_image_hashes("s_group_1", [second], min_ts=0, max_ts=2e9)
                self.assertIsNotNone(hit)
                self.assertEqual(hit[0].image_hashes, (first, second))
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_public_question_planner_chooses_tools_once(self) -> None:
        import json
        from unittest.mock import AsyncMock

        async def run():
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.detection.verification_prompt = "只采信有日期的原始公告"
            now = time.time()
            ctx = _FakeNativeCtx(self._tmp)
            ctx.call_capability = AsyncMock(return_value={"messages": [
                _make_group_msg(message_id="p", text="在补超炮", timestamp=now-20),
                _make_group_msg(session_id="elsewhere", text="其他群内容", timestamp=now-10),
            ]})
            captured = []
            p = self._build_plugin(ctx, cfg, _make_mock_decision_client(captured=captured))
            try:
                text = "这部居然都出第四季了？"
                msg = _make_group_msg(message_id="question", timestamp=now, text=text)
                task = p._dispatch(msg)
                tools = [{"name": "reply"}, {"name": "some_new_search_tool"}]
                params = dict(session_id="s_group_1", items=[{"parts": [{"text": text}]}], tool_definitions=tools)
                res = await p.on_planner_before_request(**params)
                await asyncio.wait_for(task, 2)
                self.assertIn("只采信有日期的原始公告", str(res))
                self.assertIn("不能据此认定旧闻", str(res))
                self.assertEqual(res["modified_kwargs"]["tool_definitions"], tools)
                self.assertEqual(p._stats["proactive_checks"], 0)
                self.assertEqual(await p.on_planner_before_request(**params), {})
                self.assertEqual(json.loads(captured[0]["body"]["input"])["context"], ["在补超炮"])
                self.assertEqual([x.args[0] for x in ctx.call_capability.await_args_list], ["message.get_recent"])
                self.assertFalse(ctx.llm_embed_calls or ctx.llm_generate_calls or ctx.sent_hybrids)
            finally:
                await p.on_unload()
        asyncio.run(run())

    def test_public_question_without_planner_and_non_questions(self) -> None:
        from unittest.mock import AsyncMock

        async def run():
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            ctx = _FakeNativeCtx(self._tmp)
            ctx.call_capability = AsyncMock(return_value={"success": True, "messages": []})
            p = self._build_plugin(ctx, cfg, _make_mock_decision_client())
            try:
                await p.on_receive_after_process(message=_make_group_msg(
                    text="居然已经取消了这条芯片出口限制？", timestamp=time.time()))
                await asyncio.wait_for(asyncio.gather(*list(p._bg_tasks)), 6)
                self.assertEqual(p._stats["proactive_checks"], 1)
                call = ctx.call_capability.await_args_list[-1]
                self.assertEqual(call.args[0], "maisaka.proactive.trigger")
                self.assertEqual(call.kwargs["stream_id"], "s_group_1")
                self.assertIn("自主选择", call.kwargs["intent"])
                ctx.call_capability.reset_mock()
                for i, text in enumerate(["今天吃什么？", "超炮第四季什么时候开播？", "这次怎么又延期了？"]):
                    await p.process_group_message(_make_group_msg(session_id="other", message_id=str(i), text=text))
                ctx.call_capability.assert_not_awaited()
                self.assertEqual(p._stats["intent_checks"], 1)
                self.assertFalse(ctx.sent_hybrids)
                tables = {r[0] for r in p._ensure_store()._ensure_conn().execute("SELECT name FROM sqlite_master")}
                self.assertNotIn("mars_news", tables)
                self.assertNotIn("mars_news_fts", tables)
            finally:
                await p.on_unload()
        asyncio.run(run())

    def test_planner_already_replied_while_decision_pending(self) -> None:
        from unittest.mock import AsyncMock

        async def run():
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            ctx = _FakeNativeCtx(self._tmp)
            ctx.call_capability = AsyncMock(return_value={"messages": []})
            p = self._build_plugin(ctx, cfg, _make_mock_decision_client())
            try:
                msg = _make_group_msg(message_id="q", text="超炮居然都出第四季了？", timestamp=time.time())
                task = p._dispatch(msg)
                await p.on_delivery(message=msg, reply_message_id="q", sent=True)
                await asyncio.wait_for(task, 2)
                self.assertEqual([call.args[0] for call in ctx.call_capability.await_args_list], ["message.get_recent"])
                self.assertFalse(ctx.sent_hybrids)
            finally:
                await p.on_unload()
        asyncio.run(run())

    def test_public_question_decision_skips_ambiguous_and_jokes(self) -> None:
        from unittest.mock import AsyncMock

        async def run():
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            ctx = _FakeNativeCtx(self._tmp)
            ctx.call_capability = AsyncMock(return_value={"messages": []})
            p = self._build_plugin(ctx, cfg, _make_mock_decision_client(prob=.12))
            try:
                await p.process_group_message(_make_group_msg(text="我才知道这东西居然也能飞？"))
                self.assertEqual(p._stats["intent_checks"], 1)
                self.assertEqual(ctx.call_capability.await_count, 1)
                self.assertFalse(ctx.sent_hybrids or ctx.llm_generate_calls)
            finally:
                await p.on_unload()
        asyncio.run(run())

    def test_silent_verification_requires_real_dated_evidence(self) -> None:
        import json
        from unittest.mock import AsyncMock

        async def run():
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            now = time.time()
            quote = "官方宣布科幻小说星海已经确定动画化"
            for name in ("disabled", "new", "missing", "fabricated", "confirmed", "quiet", "observe"):
                cfg.scope.respect_zero_frequency = name == "quiet"
                cfg.roast.observe_only = name == "observe"
                ctx = _FakeNativeCtx(self._tmp, frequency_adjust={"s_group_1": 0})
                hit = {"title": "正式公告", "snippet": quote, "url": "https://example.org/news"}
                if name != "missing":
                    hit["published_at"] = time.strftime("%Y-%m-%d", time.localtime(now if name == "new" else now-180*86400))
                async def cap(method, **kwargs):
                    if method == "message.get_recent":
                        return {"messages": []}
                    self.assertEqual(method, "web.search")
                    if name == "disabled":
                        raise RuntimeError("统一联网功能未启用")
                    return {"success": True, "result": {"results": [hit]}}
                ctx.call_capability = AsyncMock(side_effect=cap)
                ctx.llm.generate = AsyncMock(return_value={"response": json.dumps({
                    "verified": True, "source": 1, "quote": "捏造的完全不同的新闻内容" if name == "fabricated" else quote})})
                p = self._build_plugin(ctx, cfg, _make_mock_decision_client())
                try:
                    await p.process_group_message(_make_group_msg(text="星海居然都动画化了？", timestamp=now))
                    self.assertEqual(len(ctx.sent_hybrids), int(name == "confirmed"), name)
                    self.assertNotIn("maisaka.proactive.trigger", str(ctx.call_capability.await_args_list))
                    if name == "confirmed":
                        self.assertIn("大概 6 个月前就有消息啦", str(ctx.sent_hybrids))
                        self.assertNotIn(hit["published_at"], str(ctx.sent_hybrids))
                        self.assertIn(hit["url"], str(ctx.sent_hybrids))
                    if name not in {"confirmed", "fabricated"}:
                        ctx.llm.generate.assert_not_awaited()
                    if name in {"quiet", "observe"}:
                        ctx.call_capability.assert_not_awaited()
                finally:
                    await p.on_unload()
        asyncio.run(run())

    def test_late_news_after_ordinary_reply(self) -> None:
        async def run():
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            ctx = _FakeNativeCtx(self._tmp)
            plugin = self._build_plugin(ctx, cfg)
            try:
                text = "这都有二期了？ https://www.bilibili.com/video/BV1ab411c7mD"
                now = time.time()
                await plugin.process_group_message(_make_group_msg(
                    message_id="first", text=text, timestamp=now-7200))
                msg = _make_group_msg(message_id="ask", sender_id="u2", text=text, timestamp=now)
                task = plugin._dispatch(msg)
                await plugin.on_delivery(message=msg, reply_message_id="ask", sent=True)
                self.assertFalse(plugin._group_last_roast)
                await asyncio.wait_for(task, 2)
                self.assertEqual(len(ctx.sent_hybrids), 1)
            finally:
                await plugin.on_unload()
        asyncio.run(run())

    def test_news_followup_cooldown(self) -> None:
        from unittest.mock import AsyncMock

        async def run():
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            now = time.time()
            for name, question, age, sid, skip in (
                ("surprise", "超炮居然出新PV了？", 540, "s_group_1", True),
                ("overnight", "超炮居然出新PV了！", 23*3600, "s_group_1", True),
                ("other_event", "超炮漫画居然完结了？", 15, "s_group_1", False),
                ("expired", "超炮居然出新PV了？", 25*3600, "s_group_1", False),
                ("other_group", "超炮居然出新PV了？", 15, "s_group_2", False),
            ):
                ctx = _FakeNativeCtx(self._tmp)
                ctx.call_capability = AsyncMock(return_value={"messages": [
                    _make_group_msg(session_id=sid, message_id="news", timestamp=now-age,
                                    text="超炮第四季新 PV 公开！"),
                    *[_make_group_msg(message_id=f"chat{i}", timestamp=now-50+i, text="好耶")
                      for i in range(8) if age > 60],
                ]})
                captured = []
                p = self._build_plugin(ctx, cfg, _make_mock_decision_client(captured=captured))
                try:
                    await p.process_group_message(_make_group_msg(
                        message_id=name, timestamp=now, sender_id="u2", text=question))
                    self.assertEqual(p._stats["skipped_cooldown"], int(skip), name)
                    self.assertEqual(bool(captured), not skip, name)
                    if skip:
                        self.assertEqual([c.args[0] for c in ctx.call_capability.await_args_list], ["message.get_recent"])
                        self.assertFalse(ctx.sent_hybrids or ctx.llm_embed_calls or ctx.llm_generate_calls)
                finally:
                    await p.on_unload()
        asyncio.run(run())

    def test_rumor_and_question_never_roast_from_group_history(self) -> None:
        from unittest.mock import AsyncMock

        async def run():
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.scope.respect_zero_frequency = False
            ctx = _FakeNativeCtx(self._tmp, embeddings={"超炮": [1., 0., 0., 0.]},
                                 frequency_adjust={"s_group_1": 0})
            ctx.call_capability = AsyncMock(return_value={"success": True, "messages": [], "results": []})
            captured = []
            p = self._build_plugin(
                ctx,
                cfg,
                _make_mock_decision_client(
                    captured=captured,
                    intent_router=lambda data: (
                        ("other_skip", 0.92) if "小道消息" in data["current"] else ("verify", 0.91)
                    ),
                ),
            )
            now = time.time()
            try:
                for mid, age, text in (
                    ("pv", 18, "超炮第四季新 PV 公开了"),
                    ("old", 72, "超炮剧场版制作决定，详情稍后公布"),
                ):
                    await p.process_group_message(_make_group_msg(
                        message_id=mid, timestamp=now-age*3600, text=text), index_only=True)
                self.assertEqual(len(ctx.llm_embed_calls), 2)
                # 普通追问直接零调用跳过
                await p.process_group_message(_make_group_msg(
                    message_id="chat0", timestamp=now, sender_id="u2", text="超炮新pv出了？"))
                ctx.call_capability.assert_not_awaited()
                self.assertEqual(len(ctx.llm_embed_calls), 2)
                # 不再靠专用小道正则拦截，由 Decision(other_skip) 过滤，不发起搜索、不吐槽、不入搬运库
                await p.process_group_message(_make_group_msg(
                    message_id="chat1", timestamp=now, sender_id="u2", text="小道消息说超炮剧场版居然定档了！"))
                self.assertEqual([c.args[0] for c in ctx.call_capability.await_args_list], ["message.get_recent"])
                self.assertEqual(len(captured), 1)
                self.assertFalse(ctx.sent_hybrids or ctx.llm_generate_calls)
                ctx.call_capability.reset_mock()
                captured.clear()
                # 最近聊天已刷屏，仍可从本群已有索引识别 18 小时前的资讯。
                await p.process_group_message(_make_group_msg(
                    message_id="follow", timestamp=now, sender_id="u2", text="超炮居然出新PV了！"))
                self.assertEqual(p._stats["skipped_cooldown"], 1)
                self.assertFalse(captured)
                # 三天前有人说过，搜索无结果；即便向量完全一样也不能出警。
                await p.process_group_message(_make_group_msg(
                    message_id="query", timestamp=now, sender_id="u2", text="超炮剧场版居然制作决定了？"))
                self.assertEqual([c.args[0] for c in ctx.call_capability.await_args_list],
                                 ["message.get_recent", "message.get_recent", "web.search"])
                self.assertEqual(len(captured), 1)
                self.assertFalse(ctx.sent_hybrids or ctx.llm_generate_calls)
            finally:
                await p.on_unload()
        asyncio.run(run())

    def test_recent_image_question_without_long_term_memory(self) -> None:
        import json
        from unittest.mock import AsyncMock

        async def run():
            now = time.time()
            image = "a" * 64
            art = "b" * 64
            ctx = _FakeNativeCtx(self._tmp, image_rows={image: {
                "image_hash": image, "vlm_processed": True, "is_banned": False,
                "description": "【截图】《星海》第二季制作决定，官方发布了预告片",
            }, art: {
                "image_hash": art, "vlm_processed": True, "is_banned": False,
                "description": "【插图】《星海》女主角站在海边，背景是星空。",
            }}, embeddings={"星海": [1., 0., 0., 0.]}, frequency_adjust={"s_group_1": 0})
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.scope.respect_zero_frequency = False
            captured = []
            plugin = self._build_plugin(ctx, cfg, _make_mock_decision_client(captured=captured))
            ctx.call_capability = AsyncMock(return_value={"messages": [
                _make_group_msg(message_id="pv", timestamp=now-5, image_items=[{"hash": image}]),
            ]})
            try:
                await plugin.process_group_message(_make_group_msg(
                    message_id="first", timestamp=now-3*86400, text="《星海》第二季制作决定，官方发布了预告片"))
                await plugin.on_receive_after_process(message=_make_group_msg(
                    message_id="ask", sender_id="u2", timestamp=now, text="啊？这居然都有了？"))
                await asyncio.wait_for(asyncio.gather(*plugin._bg_tasks), 3)
                self.assertFalse(ctx.sent_hybrids)
                self.assertEqual(plugin._stats["skipped_cooldown"], 1)
                self.assertEqual(plugin._stats["intent_checks"], 0)
                # 只展示角色图时，仍允许用作品名消歧并核对旧消息。
                ctx.call_capability.return_value = {"messages": [
                    _make_group_msg(message_id="art", timestamp=now+10, image_items=[{"hash": art}]),
                ]}
                ctx.call_capability.reset_mock()
                await plugin.on_receive_after_process(message=_make_group_msg(
                    message_id="later", sender_id="u2", timestamp=now+15, text="这部居然出第二季了？"))
                await asyncio.wait_for(asyncio.gather(*plugin._bg_tasks), 3)
                self.assertIn("星海", str(json.loads(captured[-1]["body"]["input"])["context"]))
                self.assertFalse(ctx.sent_hybrids)
                self.assertEqual(ctx.call_capability.await_count, 1)
                self.assertEqual(ctx.call_capability.await_args.args[0], "message.get_recent")
            finally:
                await plugin.on_unload()
        asyncio.run(run())

    def test_main_reply_and_group_fallback(self) -> None:
        async def run():
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            ctx = _FakeNativeCtx(self._tmp)
            plugin = self._build_plugin(ctx, cfg)
            text = "快看 BV1ab411c7mD"
            now = time.time()
            try:
                for sid in ("normal", "silent", "wait", "failed", "no_id"):
                    await plugin.process_group_message(_make_group_msg(
                        session_id=sid, message_id="orig", text=text, timestamp=now-7200))
                    if sid == "silent":
                        ctx.frequency_adjust[sid] = 0
                    msg = _make_group_msg(session_id=sid, message_id="new", sender_id="u2", text=text, timestamp=now)
                    before = len(ctx.sent_hybrids)
                    task = plugin._dispatch(msg)
                    if sid != "silent":
                        async with asyncio.timeout(2):
                            while not plugin._turns[sid, "new"].note:
                                self.assertFalse(task.done())
                                await asyncio.sleep(.01)
                        items = [{"parts": [{"text": text}]}]
                        plan = await plugin.on_planner_before_request(items=items, session_id=sid)
                        self.assertIn("火星救援", str(plan))
                        again = await plugin.on_planner_before_request(**plan["modified_kwargs"])
                        self.assertEqual(str(again).count("mars:new"), 1)
                        if sid == "wait":
                            second = plugin._dispatch(dict(msg, message_id="next"))
                            await asyncio.wait_for(second, 2)
                        await plugin.on_plan(session_id=sid, output_items=[{"tool_call": {
                            "func_name": "wait" if sid == "wait" else "reply", "args": {"msg_id": "new", "seconds": 8}}}])
                        if sid == "no_id":
                            reply = await plugin.on_reply(session_id=sid, match_text=text)
                            self.assertIn("火星救援", reply["modified_kwargs"]["extra_prompt"])
                            await plugin.on_segments(session_id=sid, segments=[{"text": "昨天发过了"}])
                            await plugin.on_delivery(message={"session_id": sid, "processed_plain_text": "昨天发过了"}, sent=True)
                        elif sid != "wait":
                            self.assertEqual(await plugin.on_reply(session_id=sid, reply_message_id="other"), {})
                            reply = await plugin.on_reply(session_id=sid, reply_message_id="new", extra_prompt="原要求")
                            self.assertIn("原要求", reply["modified_kwargs"]["extra_prompt"])
                            self.assertIn("火星救援", reply["modified_kwargs"]["extra_prompt"])
                            await plugin.on_delivery(message=msg, reply_message_id="new", sent=sid == "normal")
                    await asyncio.wait_for(task, 2)
                    self.assertEqual(len(ctx.sent_hybrids)-before, int(sid not in {"normal", "no_id"}))
            finally:
                await plugin.on_unload()
        asyncio.run(run())

    def test_whitelist_url_and_default_task_roast(self) -> None:
        async def _run() -> None:
            ctx = _FakeNativeCtx(self._tmp)
            plugin = self._build_plugin(ctx)
            try:
                t0 = 1_700_000_000.0
                # 白名单模式未开启：忽略
                self.assertIsNone(
                    await plugin.process_group_message(
                        _make_group_msg(message_id="m0", timestamp=t0, text="https://www.bilibili.com/video/BV1ab411c7mD")
                    )
                )
                ok, reply, intercept = await plugin.cmd_enable(stream_id="s_group_1", group_id="10001")
                self.assertTrue(ok)
                self.assertEqual(intercept, 2)
                self.assertIn("fast_model", reply)
                ctx.sent_messages.clear()

                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m1",
                        sender_id="u1",
                        sender_name="张三",
                        timestamp=t0,
                        text="新pv出了 https://www.bilibili.com/video/BV1ab411c7mD?spm_id_from=333",
                    )
                )
                # 跨群隔离
                plugin._ensure_store().set_group_override("10002", True)
                self.assertIsNone(
                    await plugin.process_group_message(
                        _make_group_msg(
                            session_id="s_group_2",
                            group_id="10002",
                            message_id="m_g2",
                            sender_id="u3",
                            timestamp=t0 + 7200,
                            text="https://www.bilibili.com/video/BV1ab411c7mD",
                        )
                    )
                )
                # 同群 2 小时后触发
                r_mars = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m3",
                        sender_id="u2",
                        sender_name="李四",
                        timestamp=t0 + 7200,
                        text="大伙快看 BV1ab411c7mD",
                    )
                )
                assert r_mars is not None
                self.assertTrue(r_mars["triggered"])
                self.assertEqual(r_mars["match_kind"], "url")
                # 默认走商店安全的 task_name=fast_model，绝不触碰主 replyer，且通过 send.hybrid 引用回复 m3
                call = ctx.llm_generate_calls[0]
                self.assertEqual(call["kwargs"].get("task_name"), "fast_model")
                self.assertNotIn("model_name", call["kwargs"])
                self.assertIn("双子娘", call["prompt"][0]["content"])
                self.assertEqual(len(ctx.sent_hybrids), 1)
                self.assertEqual(ctx.sent_hybrids[0]["segments"][0], {"type": "reply", "data": {"target_message_id": "m3"}})
                await plugin.on_config_update("bot", {}, "1.0.0")
                await plugin.on_config_update("self", {}, "1.0.0")
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_native_images_table_reuse_cross_modal_and_decision_reject(self) -> None:
        async def _run() -> None:
            t0 = 1_700_000_000.0
            img_bytes = _make_png_bytes("grad")
            img_hash = hashlib.sha256(img_bytes).hexdigest()
            img_b64 = base64.b64encode(img_bytes).decode("ascii")

            banned_hash = "d" * 64
            illust_hash_1 = "b" * 64
            illust_hash_2 = "c" * 64

            image_rows = {
                img_hash: {
                    "image_hash": img_hash,
                    "vlm_processed": True,
                    "is_banned": False,
                    "no_file_flag": False,
                    "description": "官方公告截图：某动画第二季正式定档2027年4月开播",
                    "full_path": "",
                },
                illust_hash_1: {
                    "image_hash": illust_hash_1,
                    "vlm_processed": True,
                    "is_banned": False,
                    "description": "【插图】蓝发少女在夜晚城市天台微笑",
                },
                illust_hash_2: {
                    "image_hash": illust_hash_2,
                    "vlm_processed": True,
                    "is_banned": False,
                    "description": "【插图】蓝发少女在夜晚城市天台微笑",
                },
                banned_hash: {
                    "image_hash": banned_hash,
                    "vlm_processed": True,
                    "is_banned": True,
                    "description": "被封禁图片",
                },
            }
            embeddings = {
                "2027年4月": [1.0, 0.0, 0.0, 0.0],
                "明年四月开播": [0.98, 0.15, 0.0, 0.0],
                "新PV和声优追加": [0.95, 0.25, 0.0, 0.0],
            }
            ctx = _FakeNativeCtx(self._tmp, image_rows=image_rows, embeddings=embeddings)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.roast.group_cooldown_seconds = 10
            cfg.roast.model_name = "wb-deepseek-v4.1-flash"

            captured: list[dict[str, Any]] = []
            dc_hit = _make_mock_decision_client(choice="same_news_or_meme", prob=0.92, captured=captured)
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc_hit)
            try:
                # 1. 宿主原生图片消息（无标签默认图转文）入库
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_img",
                        sender_id="u1",
                        sender_name="情报员",
                        timestamp=t0,
                        image_items=[{"hash": img_hash, "binary_data_base64": img_b64}],
                    )
                )
                # 2. 两张【插图】跳过向量，且 banned 图被过滤 -> 0 次 Decision 调用
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_i1", sender_id="u1", timestamp=t0, image_items=[{"hash": illust_hash_1}])
                )
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_i2", sender_id="u2", timestamp=t0 + 7200, image_items=[{"hash": illust_hash_2}])
                )
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_ban", sender_id="u2", timestamp=t0 + 7200, image_items=[{"hash": banned_hash}])
                )
                await asyncio.gather(*list(plugin._bg_tasks))
                self.assertEqual(len(captured), 0)

                # 3. 3 小时后纯文本复述同一情报 -> L1 召回原生图转文 -> L2 Decision 确认 -> L3 走指定轻量模型吐槽
                r_hit = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_txt",
                        sender_id="u2",
                        sender_name="火星人",
                        timestamp=t0 + 10800,
                        text="刚听说某动画第二季明年四月开播了，大伙知道吗",
                    )
                )
                assert r_hit is not None
                self.assertTrue(r_hit["triggered"])
                self.assertEqual(r_hit["match_kind"], "vector_decision")
                self.assertEqual(ctx.llm_generate_calls[0]["kwargs"].get("model_name"), "wb-deepseek-v4.1-flash")

                # 4. 同事件新进展被 Decision 拦截，绝不误报
                await dc_hit.close()
                plugin._decision_client = _make_mock_decision_client(choice="same_event_new_update", prob=0.89)
                plugin._group_last_roast.clear()
                self.assertIsNone(
                    await plugin.process_group_message(
                        _make_group_msg(
                            message_id="m_upd",
                            sender_id="u3",
                            timestamp=t0 + 14400,
                            text="某动画第二季新PV和声优追加刚刚官宣了！",
                        )
                    )
                )
                self.assertEqual(plugin._stats["l2_decision_rejected"], 1)
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_phash_requires_one_complete_historical_group(self) -> None:
        from unittest.mock import AsyncMock
        from _slowpoke_test_pkg.image_reader import ImageDigest

        async def run():
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            plugin = self._build_plugin(_FakeNativeCtx(self._tmp), cfg)
            reader = plugin._ensure_image_reader()
            a, b, c = "0" * 16, "f" * 16, "a" * 16
            hashes = ["1" * 64, "2" * 64]
            def pair(first, second):
                return [ImageDigest(i, hashes[i], ph, "插图", "角色立绘" if ph else "", "角色立绘" if ph else "")
                        for i, ph in enumerate((first, second))]

            try:
                for sid, initial, final, expected in (
                    ("partial", pair(a, c), None, False),
                    ("reuse", pair(a, "0" * 15 + "1"), None, False),
                    ("reordered", pair(b, a), None, True),
                    ("missing", pair(a, ""), pair(a, ""), False),
                    ("late_partial", pair(c, ""), pair(c, b), False),
                    ("late_full", pair(a, ""), pair(a, b), True),
                ):
                    for mid, phashes in (("old", [a, b]), ("another", [c])):
                        plugin._ensure_store().upsert_entry(
                            session_id=sid, message_id=mid, sender_id="u1", sender_name="原发",
                            timestamp=1700000000, summary_text="角色立绘", urls=[],
                            image_hashes=[], image_phashes=phashes)
                    reader.read_message_digests = AsyncMock(side_effect=[initial, final])
                    hit = await plugin.process_group_message(_make_group_msg(
                        session_id=sid, message_id="new", timestamp=1700007200, sender_id="u2",
                        image_items=[{"hash": h} for h in hashes]))
                    self.assertEqual(bool(hit and hit["triggered"]), expected, sid)
                    self.assertEqual(reader.read_message_digests.await_count, 2 if final else 1, sid)
            finally:
                await plugin.on_unload()

        asyncio.run(run())

    def test_strict_phash_window_filters_before_ranking(self) -> None:
        store = MarsStore(self._tmp / "phash.sqlite3")
        try:
            for mid, ts, bits in (("recent", 4900, 0), ("edge", 4800, 5), ("old", 1400, 2)):
                store.upsert_entry(
                    session_id="s", message_id=mid, sender_id="u", sender_name="用户",
                    timestamp=ts, summary_text="", urls=[], image_hashes=[],
                    image_phashes=[f"{(1 << bits) - 1:016x}"])
                hit = store.find_by_phash("s", ["0" * 16], max_distance=10, min_ts=1, max_ts=4940,
                                          strict_distance=4, strict_max_ts=1400)
                self.assertEqual(hit and hit[0].message_id, None if mid == "recent" else mid)
        finally:
            store.close()

    def test_strict_phash_window_keeps_vector_decision(self) -> None:
        async def run():
            original = _make_png_bytes("grad")
            compressed = _recompress_jpeg_bytes(original)
            hashes = [hashlib.sha256(data).hexdigest() for data in (original, compressed)]
            rows = {h: {"image_hash": h, "vlm_processed": True, "is_banned": False} for h in hashes}
            ctx = _FakeNativeCtx(self._tmp, image_rows=rows, image_bytes=dict(zip(hashes, (original, compressed))),
                                 embeddings={"星海": [1., 0., 0., 0.]})
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.detection.min_age_minutes = 1
            captured = []
            plugin = self._build_plugin(ctx, cfg, _make_mock_decision_client(captured=captured))
            try:
                for sid, age, news, expected in (
                    ("early", 3599, False, None),
                    ("vector", 120, True, "vector_decision"),
                    ("boundary", 3600, True, "phash_strict"),
                    ("disabled", 60, False, "phash_strict"),
                ):
                    if sid == "disabled":
                        cfg.detection.phash_min_age_minutes = 0
                    for row in rows.values():
                        row["description"] = "【截图】星海动画官方宣布明年四月定档开播" if news else "【插图】角色立绘"
                    captured.clear()
                    for i, h in enumerate(hashes):
                        hit = await plugin.process_group_message(_make_group_msg(
                            session_id=sid, message_id=f"{sid}_{i}", sender_id=f"u{i}",
                            timestamp=1_700_000_000 + i * age, image_items=[{"hash": h}]))
                    self.assertEqual(hit and hit["match_kind"], expected, sid)
                    self.assertEqual(len(captured), int(expected == "vector_decision"), sid)
            finally:
                await plugin.on_unload()

        asyncio.run(run())

    def test_native_phash_recompression_and_zero_frequency_quiet(self) -> None:
        async def _run() -> None:
            t0 = 1_700_000_000.0
            p1 = _make_png_bytes("grad")
            p2 = _recompress_jpeg_bytes(p1)  # 压缩后 SHA-256 改变但 dHash 高度一致
            h1 = hashlib.sha256(p1).hexdigest()
            h2 = hashlib.sha256(p2).hexdigest()
            self.assertNotEqual(h1, h2)

            image_rows = {
                h1: {"image_hash": h1, "vlm_processed": True, "is_banned": False, "description": "【插图】角色立绘"},
                h2: {"image_hash": h2, "vlm_processed": True, "is_banned": False, "description": "【插图】角色立绘"},
            }
            ctx = _FakeNativeCtx(self._tmp, image_rows=image_rows, frequency_adjust={"s_group_1": 0.0})
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.scope.respect_zero_frequency = True
            plugin = self._build_plugin(ctx, cfg=cfg)
            try:
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_p1",
                        sender_id="u1",
                        timestamp=t0,
                        image_items=[{"hash": h1, "binary_data_base64": base64.b64encode(p1).decode("ascii")}],
                    )
                )
                # frequency_adjust == 0 且开启 respect_zero_frequency -> 静默不发
                r_quiet = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_p2",
                        sender_id="u2",
                        timestamp=t0 + 7200,
                        image_items=[{"hash": h2, "binary_data_base64": base64.b64encode(p2).decode("ascii")}],
                    )
                )
                assert r_quiet is not None
                self.assertFalse(r_quiet["triggered"])
                self.assertEqual(r_quiet["reason"], "zero_frequency")
                self.assertEqual(r_quiet["match_kind"], "phash_strict")

                # 恢复频率后命中 dHash 正常触发
                ctx.frequency_adjust["s_group_1"] = 1.0
                r_sent = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_p3",
                        sender_id="u3",
                        timestamp=t0 + 7500,
                        image_items=[{"hash": h2, "binary_data_base64": base64.b64encode(p2).decode("ascii")}],
                    )
                )
                assert r_sent is not None
                self.assertTrue(r_sent["triggered"])
                self.assertEqual(r_sent["match_kind"], "phash_strict")
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_notice_skipped_and_bv_extracted_from_image_description(self) -> None:
        async def _run() -> None:
            t0 = 1_700_000_000.0
            img_hash = "e" * 64
            image_rows = {
                img_hash: {
                    "image_hash": img_hash,
                    "vlm_processed": True,
                    "is_banned": False,
                    "description": "【文档】\n26年10月新番导视，请在B站戳→ BV1wge56aEJv",
                }
            }
            ctx = _FakeNativeCtx(self._tmp, image_rows=image_rows)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            plugin = self._build_plugin(ctx, cfg=cfg)
            try:
                # 1. 系统/撤回通知必须完全跳过，不写入索引
                self.assertIsNone(
                    await plugin.process_group_message(
                        _make_group_msg(
                            message_id="qq-notice-abc123",
                            timestamp=t0,
                            text="[事件-群消息撤回] ChiHo 撤回了一条消息（消息ID:-1）",
                        )
                    )
                )
                self.assertEqual(plugin._ensure_store().count_entries("s_group_1"), 0)

                # 2. 图转文中含 BV 号 -> 自动提取到 L0 URL 索引；2 小时后他人发该 BV 链接直接 L0 命中
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_doc_img",
                        sender_id="u1",
                        sender_name="老Y",
                        timestamp=t0,
                        image_items=[{"hash": img_hash}],
                    )
                )
                r_hit = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_bv_text",
                        sender_id="u2",
                        sender_name="路人",
                        timestamp=t0 + 7200,
                        text="安利一下这个新番导视 https://www.bilibili.com/video/BV1wge56aEJv",
                    )
                )
                assert r_hit is not None
                self.assertTrue(r_hit["triggered"])
                self.assertEqual(r_hit["match_kind"], "url")
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_command_permissions_blacklist_and_no_at_stripping(self) -> None:
        from maibot_sdk.components import collect_components

        async def _run() -> None:
            ctx = _FakeNativeCtx(self._tmp)
            cfg = MarsDetectorConfig()
            cfg.scope.blacklist_groups = ["99999"]
            plugin = self._build_plugin(ctx, cfg=cfg)
            try:
                import re

                cmds = {
                    c["name"]: (c.get("metadata") or {})
                    for c in collect_components(plugin)
                    if str(c.get("type") or "").upper() == "COMMAND"
                }
                self.assertEqual(cmds["mars_enable"].get("permission"), "operator")
                self.assertEqual(cmds["mars_disable"].get("permission"), "operator")
                self.assertEqual(cmds["mars_status"].get("permission"), "public")
                self.assertIsNotNone(re.match(cmds["mars_status"]["command_pattern"], "/火星救援"))
                self.assertIsNone(re.match(cmds["mars_status"]["command_pattern"], "/火星救援 开启"))
                self.assertIsNotNone(re.match(cmds["mars_enable"]["command_pattern"], "/火星救援 开启"))
                self.assertIsNotNone(re.match(cmds["mars_disable"]["command_pattern"], "/火星救援 关闭"))

                # 黑名单群执行 /火星救援 开启 应明确提示受黑名单限制
                ok, reply, _ = await plugin.cmd_enable(stream_id="s_black", group_id="99999")
                self.assertTrue(ok)
                self.assertIn("黑名单", reply)
                self.assertFalse(plugin._is_group_enabled("99999"))

                # Hook 不得剥离 @ 组件或篡改消息（保护宿主多机器人 mention 校验）
                cmd_msg = _make_group_msg(message_id="m_cmd", text="/火星救援 关闭")
                cmd_msg["is_at"] = True
                cmd_msg["raw_message"].insert(0, {"type": "at", "data": {"target_user_id": "other-bot"}})
                hook_res = await plugin.on_receive_after_process(message=cmd_msg)
                self.assertEqual(hook_res, {})
                self.assertEqual(len(plugin._bg_tasks), 0)
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_step25_post_wait_phash_non_starvation_and_image_capability(self) -> None:
        async def _run() -> None:
            t0 = 1_700_000_000.0
            p1 = _make_png_bytes("grad")
            p2 = _recompress_jpeg_bytes(p1)
            h1 = hashlib.sha256(p1).hexdigest()
            h2 = hashlib.sha256(p2).hexdigest()
            slow_hashes = [f"{i:064x}" for i in range(1, 5)]

            # 模拟真实 after_process（include_binary_data=False）：无 inline bytes，通过 image.get_by_hash 获取字节算 dHash
            image_rows: dict[str, dict[str, Any]] = {
                h1: {"image_hash": h1, "vlm_processed": True, "is_banned": False, "description": "【截图】新番定档公告"},
            }
            for sh in slow_hashes:
                image_rows[sh] = {"image_hash": sh, "vlm_processed": False, "is_banned": False, "description": ""}
            image_bytes: dict[str, bytes] = {h1: p1}

            ctx = _FakeNativeCtx(self._tmp, image_rows=image_rows, image_bytes=image_bytes)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.detection.image_wait_seconds = 1.5
            plugin = self._build_plugin(ctx, cfg=cfg)
            try:
                await plugin.on_load()
                # 1. 原图先入库（无 inline bytes，经由 image.get_by_hash 算出 dHash）
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_orig", sender_id="u1", timestamp=t0, image_items=[{"hash": h1}])
                )
                self.assertTrue(any(cap == "image.get_by_hash" for cap, _ in ctx.cap_calls))

                # 2. 启动 4 张慢图占用等待池，验证纯文本消息不被 _worker_sem 阻塞
                slow_tasks = [
                    asyncio.create_task(
                        plugin.process_group_message(
                            _make_group_msg(
                                message_id=f"m_slow_{idx}",
                                sender_id=f"u_slow_{idx}",
                                timestamp=t0 + 100 + idx,
                                image_items=[{"hash": sh}],
                            )
                        )
                    )
                    for idx, sh in enumerate(slow_hashes)
                ]
                await asyncio.sleep(0.05)

                t_start = time.monotonic()
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_fast_url_1",
                        sender_id="u10",
                        timestamp=t0,
                        text="https://example.com/news/100",
                    )
                )
                fast_hit = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_fast_url_2",
                        sender_id="u11",
                        timestamp=t0 + 7200,
                        text="https://example.com/news/100",
                    )
                )
                elapsed_fast = time.monotonic() - t_start
                assert fast_hit is not None
                self.assertTrue(fast_hit["triggered"])
                self.assertLess(elapsed_fast, 0.8)

                for st in slow_tasks:
                    st.cancel()
                await asyncio.gather(*slow_tasks, return_exceptions=True)

                # 3. 模拟首查时 h2 尚未落盘，等待期间才就绪：Step 2.5 完成后必须补查 phash 并命中
                plugin._group_last_roast.clear()

                async def _populate_h2_later() -> None:
                    await asyncio.sleep(0.12)
                    ctx.image_bytes[h2] = p2
                    ctx.image_rows[h2] = {
                        "image_hash": h2,
                        "vlm_processed": True,
                        "is_banned": False,
                        "description": "【截图】新番定档公告",
                    }

                pop_task = asyncio.create_task(_populate_h2_later())
                late_hit = await plugin.process_group_message(
                    _make_group_msg(message_id="m_late_img", sender_id="u2", timestamp=t0 + 7200, image_items=[{"hash": h2}])
                )
                await pop_task
                assert late_hit is not None
                self.assertTrue(late_hit["triggered"])
                self.assertEqual(late_hit["match_kind"], "phash_strict")
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_refusal_keeps_l0_hash_and_decision_refreshes_empty_summary(self) -> None:
        async def _run() -> None:
            t0 = 1_700_000_000.0
            refused_hash = "a" * 64
            pending_hash = "f" * 64
            image_rows = {
                refused_hash: {
                    "image_hash": refused_hash,
                    "vlm_processed": True,
                    "is_banned": False,
                    "description": "抱歉，我无法描述这张图片。",
                },
                pending_hash: {
                    "image_hash": pending_hash,
                    "vlm_processed": False,
                    "is_banned": False,
                    "description": "",
                },
            }
            ctx = _FakeNativeCtx(self._tmp, image_rows=image_rows)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.detection.image_wait_seconds = 0.0
            cfg.decision.verify_deterministic_hits = True
            captured: list[dict[str, Any]] = []
            dc = _make_mock_decision_client(choice="same_news_or_meme", prob=0.95, captured=captured)
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc)
            try:
                # 1. VLM 拒答仍应保留 L0 精确哈希，2 小时后同图重发可被捕获
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_ref1", sender_id="u1", timestamp=t0, image_items=[{"hash": refused_hash}])
                )
                hit_ref = await plugin.process_group_message(
                    _make_group_msg(message_id="m_ref2", sender_id="u2", timestamp=t0 + 7200, image_items=[{"hash": refused_hash}])
                )
                assert hit_ref is not None
                self.assertTrue(hit_ref["triggered"])
                self.assertEqual(hit_ref["match_kind"], "image_hash")

                # 2. 旧图未完成 VLM 时摘要为空串（不造假占位符），后续 VLM 落库后 Decision 应拿到刷新后的真实描述
                plugin._group_last_roast.clear()
                captured.clear()
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_ph1", sender_id="u1", timestamp=t0, image_items=[{"hash": pending_hash}])
                )
                stored = plugin._ensure_store().find_by_image_hashes("s_group_1", [pending_hash], min_ts=0, max_ts=2e9)
                assert stored is not None
                self.assertEqual(stored[0].summary_text, "")
                ctx.image_rows[pending_hash]["vlm_processed"] = True
                ctx.image_rows[pending_hash]["description"] = "官宣某作品剧场版定档冬季上映"
                hit_ph = await plugin.process_group_message(
                    _make_group_msg(message_id="m_ph2", sender_id="u2", timestamp=t0 + 7200, image_items=[{"hash": pending_hash}])
                )
                assert hit_ph is not None
                self.assertTrue(hit_ph["triggered"])
                self.assertEqual(len(captured), 1)
                self.assertIn("剧场版定档冬季上映", captured[0]["body"]["input"])
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_store_sender_filter_limit_prune_roast_cooldown_and_hybrid_fallback(self) -> None:
        async def _run() -> None:
            t0 = 1_700_000_000.0
            # 1. SQL 同人过滤不受 10 条上限遮蔽，且 prune_session 清理两张索引表
            store = MarsStore(self._tmp / "store_unit.sqlite3")
            try:
                store.upsert_entry(
                    session_id="s1",
                    message_id="m_other",
                    sender_id="u_other",
                    sender_name="原发",
                    timestamp=t0 + 100,
                    summary_text="旧新闻",
                    urls=["https://example.com/a"],
                    image_hashes=["1" * 64],
                )
                for idx in range(12):
                    store.upsert_entry(
                        session_id="s1",
                        message_id=f"m_spam_{idx}",
                        sender_id="u_spam",
                        sender_name="刷屏人",
                        timestamp=t0 + 10 + idx,
                        summary_text="同人重发",
                        urls=["https://example.com/a"],
                        image_hashes=["1" * 64],
                    )
                # u_spam 的 12 条更早于 m_other，但均晚于 cutoff(t0)，SQL 过滤后仍应命中 u_other
                hit_u = store.find_by_urls(
                    "s1",
                    ["https://example.com/a"],
                    min_ts=t0,
                    max_ts=t0 + 500,
                    exclude_message_id="m_now",
                    same_sender_id="u_spam",
                    same_sender_cutoff_ts=t0,
                )
                assert hit_u is not None
                self.assertEqual(hit_u[0].message_id, "m_other")

                pruned = store.prune_session("s1", max_age_seconds=60.0, max_records=100, now=t0 + 10000)
                self.assertEqual(pruned, 13)
                self.assertEqual(store.count_entries("s1"), 0)
            finally:
                store.close()

            # 2. roast_empty 应施加短冷却；send.hybrid 返回 False 应记录告警并回退 send.text
            ctx = _FakeNativeCtx(self._tmp, roast_reply="", hybrid_succeeds=False)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.roast.group_cooldown_seconds = 180
            plugin = self._build_plugin(ctx, cfg=cfg)
            try:
                await plugin.process_group_message(
                    _make_group_msg(message_id="m1", sender_id="u1", timestamp=t0, text="https://example.com/x")
                )
                r_empty = await plugin.process_group_message(
                    _make_group_msg(message_id="m2", sender_id="u2", timestamp=t0 + 7200, text="https://example.com/x")
                )
                assert r_empty is not None
                self.assertEqual(r_empty["reason"], "roast_empty")
                r_cool = await plugin.process_group_message(
                    _make_group_msg(message_id="m3", sender_id="u3", timestamp=t0 + 7210, text="https://example.com/x")
                )
                assert r_cool is not None
                self.assertEqual(r_cool["reason"], "group_cooldown")

                plugin._group_last_roast.clear()
                ctx.roast_reply = "火星救援成功！"
                r_fb = await plugin.process_group_message(
                    _make_group_msg(message_id="m4", sender_id="u4", timestamp=t0 + 7220, text="https://example.com/x")
                )
                assert r_fb is not None
                self.assertTrue(r_fb["triggered"])
                self.assertEqual(len(ctx.sent_messages), 1)
                self.assertTrue(any("send.hybrid 返回未成功" in msg for lvl, msg in ctx.logger.logs if lvl == "warning"))
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_wait_image_row_extends_poll_limit_for_later_caller(self) -> None:
        async def _run() -> None:
            h = "9" * 64
            ctx = _FakeNativeCtx(
                self._tmp,
                image_rows={h: {"image_hash": h, "vlm_processed": False, "is_banned": False, "description": ""}},
            )
            reader = NativeImageReader()
            try:
                now = time.monotonic()
                t1 = asyncio.create_task(reader.wait_image_row(ctx, h, deadline=now + 0.15))
                await asyncio.sleep(0.03)
                # 第二个调用方截止时间更晚，应延长 watcher 的 poll_limit 而不是早退
                t2 = asyncio.create_task(reader.wait_image_row(ctx, h, deadline=now + 0.8))
                await asyncio.sleep(0.22)
                ctx.image_rows[h]["vlm_processed"] = True
                ctx.image_rows[h]["description"] = "延迟落库描述"
                r1, r2 = await asyncio.gather(t1, t2)
                self.assertIsNotNone(r1)
                assert r2 is not None
                self.assertTrue(r2["vlm_processed"])
                self.assertEqual(r2["description"], "延迟落库描述")
            finally:
                await reader.close()

        asyncio.run(_run())

    def test_observe_hook_lazy_backfill_and_planner_before_request_sync(self) -> None:
        from maibot_sdk.components import collect_components

        async def _run() -> None:
            t0 = time.time() - 60.0
            late_hash = "7" * 64
            image_rows = {
                late_hash: {
                    "image_hash": late_hash,
                    "vlm_processed": False,
                    "is_banned": False,
                    "description": "",
                }
            }
            embeddings = {
                "三体动画重置版": [1.0, 0.0, 0.0, 0.0],
                "三体重置版定档": [0.99, 0.1, 0.0, 0.0],
            }
            ctx = _FakeNativeCtx(self._tmp, image_rows=image_rows, embeddings=embeddings)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.detection.image_wait_seconds = 0.0
            dc = _make_mock_decision_client(choice="same_news_or_meme", prob=0.93)
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc)
            try:
                # 1. 验证 Hook 模式与注册：after_process 为 OBSERVE，planner.before_request 已注册
                hooks = {
                    (c.get("metadata") or {}).get("hook"): (c.get("metadata") or {})
                    for c in collect_components(plugin)
                    if str(c.get("type") or "").upper() == "HOOK_HANDLER"
                }
                self.assertEqual(hooks["chat.receive.after_process"].get("mode"), "observe")
                self.assertEqual(hooks["maisaka.planner.before_request"].get("mode"), "blocking")

                # 2. 新图入站时 VLM 未完成（且不死等），入库后登记待懒补录
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_late_vlm",
                        sender_id="u1",
                        sender_name="情报员",
                        timestamp=t0,
                        text="大伙看图",
                        image_items=[{"hash": late_hash}],
                    )
                )
                self.assertIn("s_group_1", plugin._sessions_with_pending_images)

                # 3. 随后宿主 VLM 落库，触发 maisaka.planner.before_request -> 非阻塞唤醒懒补录（且不倒追吐槽）
                ctx.image_rows[late_hash]["vlm_processed"] = True
                ctx.image_rows[late_hash]["description"] = "【截图】官宣三体动画重置版定档明年，详见 BV1ab411c7mD"
                planner_res_idle = await plugin.on_planner_before_request(
                    items=[{"item_type": "SystemMessageItem", "parts": [{"type": "text", "text": "sys"}]}],
                    session_id="s_group_1",
                    tool_definitions=[{"type": "function", "function": {"name": "wait"}}],
                )
                self.assertEqual(planner_res_idle, {})
                if plugin._bg_tasks:
                    await asyncio.gather(*list(plugin._bg_tasks))

                self.assertEqual(plugin._stats["lazy_backfilled"], 1)
                self.assertEqual(plugin._stats["roasts_sent"], 0)
                self.assertNotIn("s_group_1", plugin._sessions_with_pending_images)

                # 4. 补录后图内 BV 已入 L0 索引，2 小时后纯文本复述也可经 L1 向量 + Decision 命中火星并吐槽
                hit_vec = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_repost_txt",
                        sender_id="u2",
                        sender_name="火星人",
                        timestamp=t0 + 7200.0,
                        text="听说了吗三体重置版定档明年播出了！",
                    )
                )
                assert hit_vec is not None
                self.assertTrue(hit_vec["triggered"])
                self.assertEqual(hit_vec["match_kind"], "vector_decision")

                # 5. 发出吐槽后：子代理不消费提醒；主 Planner 首次在尾部拿到一次性防重提示，二次调用恢复空操作
                base_items = [
                    {"item_type": "SystemMessageItem", "parts": [{"type": "text", "text": "sys"}]},
                    {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": "hi"}]},
                ]
                subagent_res = await plugin.on_planner_before_request(
                    items=base_items,
                    session_id="s_group_1",
                    tool_definitions=[{"type": "function", "function": {"name": "web_search"}}],
                )
                self.assertEqual(subagent_res, {})

                main_res = await plugin.on_planner_before_request(
                    items=base_items,
                    session_id="s_group_1",
                    tool_definitions=[{"type": "function", "function": {"name": "wait"}}],
                )
                self.assertEqual(main_res.get("action"), "continue")
                mod_items = main_res["modified_kwargs"]["items"]
                self.assertEqual(len(mod_items), 3)
                # 静态系统前缀完全不变，仅在尾部追加 UserMessageItem
                self.assertEqual(mod_items[0], base_items[0])
                self.assertEqual(mod_items[-1]["item_type"], "UserMessageItem")
                self.assertIn("火星救援状态提示", mod_items[-1]["parts"][0]["text"])

                # 已被消费，下一轮恢复无修改
                second_res = await plugin.on_planner_before_request(
                    items=base_items,
                    session_id="s_group_1",
                    tool_definitions=[{"type": "function", "function": {"name": "wait"}}],
                )
                self.assertEqual(second_res, {})
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_legacy_1_4_sdk_and_host_compat_fallbacks(self) -> None:
        async def _run() -> None:
            t0 = 1_700_000_000.0
            # 模拟 MaiBot 1.4.0 根目录与磁盘图片
            fake_root = self._tmp / "maibot_1_4"
            (fake_root / "data" / "images").mkdir(parents=True, exist_ok=True)
            (fake_root / "bot.py").write_text("# legacy host stub\n", encoding="utf-8")

            p1 = _make_png_bytes("grad")
            p2 = _recompress_jpeg_bytes(p1)
            h1 = hashlib.sha256(p1).hexdigest()
            h2 = hashlib.sha256(p2).hexdigest()
            (fake_root / "data" / "images" / f"{h1}.png").write_bytes(p1)
            (fake_root / "data" / "images" / f"{h2}.jpg").write_bytes(p2)

            llm_calls: list[dict[str, Any]] = []
            embed_cap_calls: list[dict[str, Any]] = []
            sent_texts: list[str] = []

            async def _legacy_config_get(key: str, default: Any = None) -> Any:
                return {
                    "bot.nickname": "旧版麦麦",
                    "bot.qq_account": "legacy-bot",
                    "personality.personality": "嘴毒热心群友",
                    "personality.reply_style": "简短吐槽",
                }.get(key, default)

            async def _legacy_llm_generate(prompt: Any, model: str = "", temperature: float = 0.7, max_tokens: int = 200) -> dict[str, Any]:
                # 不接受 task_name / model_name，且 1.4.0 没有 fast_model，仅 utils 成功
                llm_calls.append({"model": model, "prompt": prompt})
                if model == "fast_model":
                    return {"success": False, "error": "unknown task fast_model"}
                return {"success": True, "response": "火星啦老铁，早发过啦！"}

            async def _legacy_llm_embed_type_error(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
                raise TypeError("legacy embed signature mismatch")

            async def _legacy_call_capability(capability: str, **kwargs: Any) -> Any:
                if capability == "image.get_by_hash":
                    return {"success": False, "error": "未注册的能力: image.get_by_hash"}
                if capability == "personality.get_current":
                    return {"success": False, "error": "未注册的能力: personality.get_current"}
                if capability == "llm.embed":
                    embed_cap_calls.append(dict(kwargs))
                    return {"success": True, "embedding": [1.0, 0.0, 0.0, 0.0]}
                return {"success": False}

            async def _legacy_db_get(model_name: str, filters: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
                h = str(filters.get("image_hash") or "").lower()
                # 模拟旧表无 vlm_processed 列，直接带 description 和 full_path
                if model_name == "Images" and h in (h1, h2):
                    ext = "png" if h == h1 else "jpg"
                    return {
                        "success": True,
                        "data": {
                            "image_hash": h,
                            "description": "官方公告截图：某大型周年庆活动将于下周五正式开启",
                            "full_path": f"data/images/{h}.{ext}",
                            "is_banned": False,
                            "no_file_flag": False,
                        },
                    }
                return {"success": True, "data": None}

            async def _legacy_send_text(text: str, stream_id: str, **_kwargs: Any) -> bool:
                sent_texts.append(text)
                return True

            legacy_ctx = SimpleNamespace(
                paths=SimpleNamespace(data_dir=fake_root / "data" / "plugins" / "chiho.slowpoke", runtime_dir=fake_root),
                logger=_FakeLogger(),
                config=SimpleNamespace(get=_legacy_config_get),
                llm=SimpleNamespace(generate=_legacy_llm_generate, embed=_legacy_llm_embed_type_error),
                db=SimpleNamespace(get=_legacy_db_get),
                send=SimpleNamespace(text=_legacy_send_text),
                call_capability=_legacy_call_capability,
            )

            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            plugin = self._build_plugin(legacy_ctx, cfg=cfg)  # type: ignore[arg-type]
            try:
                # 1. 无 image.get_by_hash -> 回退本地 data/images 算 dHash；无 vlm_processed 字段 -> 正常读取 description；
                #    旧 embed TypeError -> 回退 call_capability("llm.embed")
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_leg1", sender_id="u1", timestamp=t0, image_items=[{"hash": h1}])
                )
                self.assertEqual(len(embed_cap_calls), 1)

                # 2. 二次压缩图经本地 dHash 命中；无 ctx.personality -> 回退 config.get；
                #    旧 llm.generate TypeError + 无 fast_model -> 自动回退 model="utils" 并通过 send.text 发出
                res = await plugin.process_group_message(
                    _make_group_msg(message_id="m_leg2", sender_id="u2", timestamp=t0 + 7200.0, image_items=[{"hash": h2}])
                )
                assert res is not None
                self.assertTrue(res["triggered"])
                self.assertEqual(res["match_kind"], "phash_strict")
                self.assertEqual([c["model"] for c in llm_calls], ["fast_model", "utils"])
                self.assertIn("旧版麦麦", llm_calls[-1]["prompt"][0]["content"])
                self.assertIn("嘴毒热心群友", llm_calls[-1]["prompt"][0]["content"])
                self.assertEqual(sent_texts, ["火星啦老铁，早发过啦！"])
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_cross_language_relaxed_threshold_and_same_lang_strict_gate(self) -> None:
        async def _run() -> None:
            t0 = 1_700_000_000.0
            # cos([1, 0], [0.56, 0.8285]) ≈ 0.56 -> 低于普通门槛 0.66，但高于跨语种门槛 0.52
            embeddings = {
                "TVアニメ『葬送のフリーレン』第2期放送決定": [1.0, 0.0, 0.0, 0.0],
                "听说芙莉莲第二季定档明年一月开播了": [0.56, 0.8284926, 0.0, 0.0],
                "今天中午吃拉面还是盖浇饭比较好呢": [0.0, 0.0, 1.0, 0.0],
                "晚上打算去吃顿好吃的烤肉庆祝一下": [0.0, 0.0, 0.56, 0.8284926],
            }
            ctx = _FakeNativeCtx(self._tmp, embeddings=embeddings)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            captured: list[dict[str, Any]] = []
            dc = _make_mock_decision_client(choice="same_news_or_meme", prob=0.91, captured=captured)
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc)
            try:
                # 1. 日文首发 + 3小时后中文搬运（sim=0.56）：跨语种门槛 0.52 放行 -> Decision 确认 -> 触发火星
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_jp",
                        sender_id="u1",
                        sender_name="日文速报",
                        timestamp=t0,
                        text="TVアニメ『葬送のフリーレン』第2期放送決定！",
                    )
                )
                r_zh = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_zh",
                        sender_id="u2",
                        sender_name="中文搬运",
                        timestamp=t0 + 10800.0,
                        text="听说芙莉莲第二季定档明年一月开播了",
                    )
                )
                assert r_zh is not None
                self.assertTrue(r_zh["triggered"])
                self.assertEqual(len(captured), 1)
                self.assertIn("跨语种语义向量相似度", captured[0]["body"]["input"])

                # 2. 同语种普通闲聊同样 sim=0.56：严守 0.66，绝不触发 Decision
                plugin._group_last_roast.clear()
                captured.clear()
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_chat1",
                        sender_id="u3",
                        timestamp=t0,
                        text="今天中午吃拉面还是盖浇饭比较好呢",
                    )
                )
                r_chat2 = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_chat2",
                        sender_id="u4",
                        timestamp=t0 + 10800.0,
                        text="晚上打算去吃顿好吃的烤肉庆祝一下",
                    )
                )
                self.assertIsNone(r_chat2)
                await asyncio.gather(*list(plugin._bg_tasks))
                self.assertEqual(len(captured), 0)
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_redact_preserves_dates_sales_and_authors_while_hiding_privacy(self) -> None:
        from _slowpoke_test_pkg.decision_client import redact

        news = (
            "发布者“名作之壁吧_壁姐姐”：《某科学的超电磁炮F》定档 2027-04-12 与 2027/05/01 开播，"
            "累计10000册、系列累计4000万部，原作/作者：镰池和马"
        )
        out_news = redact(news)
        for kept in ("2027-04-12", "2027/05/01", "10000册", "4000万部", "作者：镰池和马", "名作之壁吧_壁姐姐"):
            self.assertIn(kept, out_news)

        private = (
            "联系我 test@example.com 或 https://example.com/a @alice "
            "手机号：138-1234-5678 国际+86 13912345678 QQ：123456 群号：743390727 "
            "token=sk-1234567890123456789012345678"
        )
        out_priv = redact(private)
        for hidden in (
            "test@example.com",
            "https://example.com/a",
            "@alice",
            "138-1234-5678",
            "13912345678",
            "123456",
            "743390727",
            "sk-1234567890123456789012345678",
        ):
            self.assertNotIn(hidden, out_priv)

    def test_24h_shared_news_survives_500_spam_and_repost_stays_independent(self) -> None:
        """刷屏 50/200/500 条后，24 小时内常规已分享资讯仍可语义召回阻止跟问误出警；搬运撞车独立运行不受 24h 影响。"""
        import json
        from unittest.mock import AsyncMock

        async def _run() -> None:
            now = time.time()
            embeddings = {
                "超炮": [1.0, 0.0, 0.0, 0.0],
                "炮姐": [0.92, 0.3919, 0.0, 0.0],
                "某科学的超电磁炮": [0.95, 0.3122, 0.0, 0.0],
            }
            ctx = _FakeNativeCtx(self._tmp, embeddings=embeddings, frequency_adjust={"s_group_1": 0})
            ctx.call_capability = AsyncMock(return_value={
                "success": True,
                "messages": [
                    _make_group_msg(message_id=f"spam_{i}", timestamp=now - 100 + i, text=f"刷屏水群消息哈哈{i}")
                    for i in range(20)
                ],
                "results": [],
            })
            captured: list[dict[str, Any]] = []

            def router(payload: dict[str, Any]) -> tuple[str, float]:
                evts = payload.get("recent_events_24h") or []
                if any("四月" in e.get("summary", "") for e in evts):
                    return "recent_followup", 0.94
                return "verify", 0.91

            dc = _make_mock_decision_client(captured=captured, intent_router=router)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.scope.respect_zero_frequency = False
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc)
            try:
                # 1. 发一条常规正式官宣（10 小时前）入库
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="formal_news_1",
                        sender_id="u1",
                        timestamp=now - 10 * 3600,
                        text="正式官宣：某科学的超电磁炮第四季定档今年四月开播！",
                    )
                )
                self.assertEqual(len(captured), 0)

                # 2. 普通追问与日常闲聊不产生额外 Embedding/LLM 调用
                embeds_before_chat = len(ctx.llm_embed_calls)
                for idx, txt in enumerate(("超炮新PV出了？", "晚饭吃啥呀？", "今天好累了呀", "哈哈确实笑死")):
                    await plugin.process_group_message(
                        _make_group_msg(
                            message_id=f"chat_idle_{idx}",
                            sender_id="u9",
                            timestamp=now - 5000 + idx,
                            text=txt,
                        )
                    )
                self.assertEqual(len(ctx.llm_embed_calls), embeds_before_chat)

                # 3. 刷屏 50 / 200 / 500 条后，群友用角色名+固定句式提问仍能从 24h 向量库召回并拦截
                from _slowpoke_test_pkg.features import pack_vector
                store = plugin._ensure_store()
                spam_blob = pack_vector([0.0, 0.0, 0.0, 1.0])
                inserted = 0
                for target_spam in (50, 200, 500):
                    while inserted < target_spam:
                        inserted += 1
                        store.upsert_entry(
                            session_id="s_group_1",
                            message_id=f"spam_row_{inserted}",
                            sender_id="u8",
                            sender_name="水群人",
                            timestamp=now - 3600 + inserted,
                            summary_text=f"无关日常刷屏内容编号{inserted}今天天气真不错",
                            embedding_blob=spam_blob,
                            embedding_dim=4,
                        )
                    plugin._verdict_cache.clear()
                    plugin._verification_times.clear()
                    captured.clear()
                    await plugin.process_group_message(
                        _make_group_msg(
                            message_id=f"q_paodie_{target_spam}",
                            sender_id="u2",
                            timestamp=now,
                            text="炮姐居然四月播？",
                        )
                    )
                    self.assertEqual(len(captured), 1, f"spam={target_spam}")
                    sent_payload = json.loads(captured[0]["body"]["input"])
                    self.assertEqual(len(sent_payload["recent_events_24h"]), 1, f"spam={target_spam}")
                    self.assertIn("某科学的超电磁炮第四季定档今年四月开播", sent_payload["recent_events_24h"][0]["summary"])
                self.assertNotIn("web.search", str(ctx.call_capability.await_args_list))
                self.assertFalse(ctx.sent_hybrids)

                # 4. 搬运撞车不受 24h 跟问冷却影响：另一人重复搬运同一正式消息，照常走 L1+L2 火星吐槽！
                res_repost = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="formal_news_2",
                        sender_id="u4",
                        timestamp=now + 60,
                        text="刚刚看到某科学的超电磁炮第四季定档今年四月开播！",
                    )
                )
                assert res_repost is not None
                self.assertTrue(res_repost["triggered"])
                self.assertEqual(res_repost["match_kind"], "vector_decision")
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_semantic_24h_protection_fullname_image_and_distinct_events(self) -> None:
        """场景 1/3/4/5/8：全称→简称、图片资讯→文字感叹、同主体不同事件（辞职 vs 复职）、超 24h 旧闻允许核查。"""
        import json
        from unittest.mock import AsyncMock

        async def _run() -> None:
            now = time.time()
            img_hash = "c" * 64
            image_rows = {
                img_hash: {
                    "image_hash": img_hash,
                    "vlm_processed": True,
                    "is_banned": False,
                    "description": "【截图】官宣《某科学的超电磁炮》第四季新PV正式公开，将于明年放送",
                }
            }
            embeddings = {
                "超电磁炮": [1.0, 0.0, 0.0, 0.0],
                "超炮": [0.90, 0.4359, 0.0, 0.0],
                "CEO": [0.0, 0.0, 1.0, 0.0],
                "星海": [0.0, 1.0, 0.0, 0.0],
            }
            ctx = _FakeNativeCtx(self._tmp, image_rows=image_rows, embeddings=embeddings, frequency_adjust={"s_group_1": 0})
            old_pub = time.strftime("%Y-%m-%d", time.localtime(now - 90 * 86400))
            old_quote = "官方早在三个月前就已公开星海动画化企划"

            async def fake_cap(method: str, **kwargs: Any) -> dict[str, Any]:
                if method == "message.get_recent":
                    return {"messages": []}
                if method == "web.search":
                    q = str(kwargs.get("query") or "")
                    if "星海" in q:
                        return {
                            "success": True,
                            "result": {
                                "results": [
                                    {"title": "旧闻报道", "snippet": old_quote, "url": "https://example.org/star", "published_at": old_pub}
                                ]
                            },
                        }
                    return {"success": True, "result": {"results": []}}
                return {"success": False}

            ctx.call_capability = AsyncMock(side_effect=fake_cap)
            ctx.llm.generate = AsyncMock(return_value={"response": json.dumps({"verified": True, "source": 1, "quote": old_quote})})
            captured: list[dict[str, Any]] = []

            def router(payload: dict[str, Any]) -> tuple[str, float]:
                cur = payload["current"]
                evts = payload.get("recent_events_24h") or []
                if "超炮" in cur and any("超电磁炮" in e["summary"] and "PV" in e["summary"] for e in evts):
                    return "recent_followup", 0.95
                if "辞职" in cur and any("辞职" in e["summary"] for e in evts):
                    return "recent_followup", 0.93
                if "复职" in cur:
                    # 同一人物但不同事件（辞职 != 复职），不判近期跟问
                    return "verify", 0.90
                return "verify", 0.92

            dc = _make_mock_decision_client(captured=captured, intent_router=router)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.scope.respect_zero_frequency = False
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc)
            try:
                # 1. 图片资讯入库（3 小时前，全称《某科学的超电磁炮》）
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="img_pv",
                        sender_id="u1",
                        timestamp=now - 3 * 3600,
                        image_items=[{"hash": img_hash}],
                    )
                )
                # 群友用简称文字感叹“超炮新PV居然出了？” -> 24h 向量召回图转文送 Decision -> 拦截，0 搜索 0 提醒
                await plugin.process_group_message(
                    _make_group_msg(message_id="q_short_pv", sender_id="u2", timestamp=now, text="超炮新PV居然出了？")
                )
                self.assertEqual(len(captured), 1)
                self.assertIn("超电磁炮", json.dumps(captured[-1]["body"]["input"], ensure_ascii=False))
                self.assertFalse(ctx.sent_hybrids)

                # 2. 跨领域新闻：A媒体报道“某公司CEO今日宣布辞职” -> B问“某公司CEO居然辞职了？”被拦截（进缓存）；
                #    随后 C 问同人物不同事件“某公司CEO居然又复职了？” -> 事件词冲突（辞职 vs 复职）绝不被旧缓存误拦，照常进 Decision！
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="ceo_resign",
                        sender_id="u1",
                        timestamp=now - 2 * 3600,
                        text="A媒体报道某科技公司CEO今日正式宣布辞职离任",
                    )
                )
                plugin._verification_times.clear()
                await plugin.process_group_message(
                    _make_group_msg(message_id="q_ceo_resign", sender_id="u2", timestamp=now + 10, text="听说那位CEO居然辞职了？")
                )
                self.assertEqual(plugin._stats["intent_checks"], 2)

                # 问同一人物的不同事件“复职”：不得命中“辞职”的缓存
                await plugin.process_group_message(
                    _make_group_msg(message_id="q_ceo_return", sender_id="u3", timestamp=now + 20, text="那位CEO居然又复职了？")
                )
                self.assertEqual(plugin._stats["intent_checks"], 3)
                self.assertEqual(plugin._stats["verdict_cache_hits"], 0)

                # 3. 超过 24 小时（30 小时前发过）且存在 90 天前可靠公开证据 -> 不受 24h 保护拦截，正常核查提醒
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="old_star",
                        sender_id="u1",
                        timestamp=now - 30 * 3600,
                        text="星海动画化企划公开的消息大家看了吗",
                    ),
                    index_only=True,
                )
                plugin._verification_times.clear()
                plugin._group_last_roast.clear()
                await plugin.process_group_message(
                    _make_group_msg(message_id="q_star_old", sender_id="u4", timestamp=now + 30, text="星海居然动画化了？")
                )
                self.assertEqual(len(ctx.sent_hybrids), 1)
                self.assertIn("大概 3 个月前就有消息啦", str(ctx.sent_hybrids[0]))
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_multi_user_verdict_cache_isolation_and_error_not_cached(self) -> None:
        """场景 6/9：多人连续问同一事件命中缓存减少 Decision/搜索调用；跨群完全隔离；搜索异常绝不写入缓存。"""
        from unittest.mock import AsyncMock

        async def _run() -> None:
            now = time.time()
            embeddings = {
                "芯片": [1.0, 0.0, 0.0, 0.0],
                "出口禁令": [0.97, 0.2431, 0.0, 0.0],
                "火星探索": [0.0, 1.0, 0.0, 0.0],
            }
            ctx = _FakeNativeCtx(
                self._tmp,
                embeddings=embeddings,
                frequency_adjust={"s_group_1": 0, "s_group_2": 0},
            )
            search_calls: list[str] = []
            fail_search = False

            async def fake_cap(method: str, **kwargs: Any) -> dict[str, Any]:
                if method == "message.get_recent":
                    return {"messages": []}
                if method == "web.search":
                    search_calls.append(str(kwargs.get("query") or ""))
                    if fail_search:
                        raise RuntimeError("search backend timeout")
                    return {"success": True, "result": {"results": []}}
                return {"success": False}

            ctx.call_capability = AsyncMock(side_effect=fake_cap)
            captured: list[dict[str, Any]] = []
            dc = _make_mock_decision_client(captured=captured, intent_choice="verify", prob=0.92)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.scope.respect_zero_frequency = False
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc)
            try:
                # 1. 群 A：第 1 人询问芯片出口禁令 -> 1 次 Decision + 1 次搜索（无结果 -> 缓存 no_public_evidence）
                await plugin.process_group_message(
                    _make_group_msg(
                        session_id="s_group_1",
                        group_id="10001",
                        message_id="g1_q1",
                        sender_id="u1",
                        timestamp=now,
                        text="芯片出口禁令居然已经取消了？",
                    )
                )
                self.assertEqual(plugin._stats["intent_checks"], 1)
                self.assertEqual(len(search_calls), 1)

                # 2. 群 A：第 2 人同义换说法再问（sim=0.97 >= 0.86，事件词兼容）-> 命中语义缓存，0 Decision、0 搜索！
                await plugin.process_group_message(
                    _make_group_msg(
                        session_id="s_group_1",
                        group_id="10001",
                        message_id="g1_q2",
                        sender_id="u2",
                        timestamp=now + 10,
                        text="出口禁令竟然真的取消了？",
                    )
                )
                # 3. 群 A：第 3 人原话复读 -> 命中精确指纹缓存，0 Embedding、0 Decision、0 搜索！
                embeds_before_exact = len(ctx.llm_embed_calls)
                await plugin.process_group_message(
                    _make_group_msg(
                        session_id="s_group_1",
                        group_id="10001",
                        message_id="g1_q3",
                        sender_id="u3",
                        timestamp=now + 20,
                        text="芯片出口禁令居然已经取消了？",
                    )
                )
                self.assertEqual(len(ctx.llm_embed_calls), embeds_before_exact)
                self.assertEqual(plugin._stats["intent_checks"], 1)
                self.assertEqual(len(search_calls), 1)
                self.assertEqual(plugin._stats["verdict_cache_hits"], 2)

                # 4. 群 B（不同群聊）：问完全一样的问题绝不受群 A 缓存影响，独立触发 Decision 与搜索！
                await plugin.process_group_message(
                    _make_group_msg(
                        session_id="s_group_2",
                        group_id="10002",
                        message_id="g2_q1",
                        sender_id="u9",
                        timestamp=now + 30,
                        text="芯片出口禁令居然已经取消了？",
                    )
                )
                self.assertEqual(plugin._stats["intent_checks"], 2)
                self.assertEqual(len(search_calls), 2)

                # 5. 搜索服务异常时绝不写入否定缓存：恢复后同群再次询问仍能正常核查
                fail_search = True
                plugin._verification_times.clear()
                await plugin.process_group_message(
                    _make_group_msg(
                        session_id="s_group_1",
                        group_id="10001",
                        message_id="g1_err1",
                        sender_id="u5",
                        timestamp=now + 40,
                        text="火星探索计划居然取消了？",
                    )
                )
                self.assertEqual(plugin._stats["intent_checks"], 3)
                fail_search = False
                plugin._web_pause_until = 0.0
                await plugin.process_group_message(
                    _make_group_msg(
                        session_id="s_group_1",
                        group_id="10001",
                        message_id="g1_err2",
                        sender_id="u6",
                        timestamp=now + 50,
                        text="火星探索计划居然取消了？",
                    )
                )
                self.assertEqual(plugin._stats["intent_checks"], 4)
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_five_review_regressions_repost_bypass_submitted_cache_cooldown_pv_and_24h_ttl(self) -> None:
        """回归验证 5 项深度审查问题：含“已经/居然是真的”纯文字搬运撞车、submitted 缓存区分、核查不抢搬运冷却、中文连写 PV 边界与 24h TTL 上限。"""
        from unittest.mock import AsyncMock
        from _slowpoke_test_pkg import native_memory
        from _slowpoke_test_pkg.features import pack_vector

        async def _run() -> None:
            now = time.time()
            # 1. P0-1：含“已经”或“居然是真的！”的纯文字官宣搬运绝不被 possible_question 豁免，照常撞车！
            embeddings = {
                "某科学的超电磁炮": [1.0, 0.0, 0.0, 0.0],
                "超炮": [0.95, 0.3122, 0.0, 0.0],
            }
            ctx = _FakeNativeCtx(self._tmp, embeddings=embeddings)
            ctx.call_capability = AsyncMock(return_value={"success": True, "messages": []})
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.roast.planner_first = False
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=_make_mock_decision_client())
            try:
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="orig_news",
                        sender_id="u1",
                        timestamp=now - 7200,
                        text="官方宣布《某科学的超电磁炮》第四季定档明年四月开播，并公开主视觉图",
                    )
                )
                for idx, repost_text in enumerate(
                    (
                        "官方已经宣布《某科学的超电磁炮》第四季定档明年四月开播，并公开主视觉图",
                        "居然是真的！官方宣布《某科学的超电磁炮》第四季定档明年四月开播，并公开主视觉图",
                    ),
                    start=1,
                ):
                    plugin._group_last_roast.clear()
                    plugin._event_last_roast.clear()
                    hit = await plugin.process_group_message(
                        _make_group_msg(
                            message_id=f"repost_{idx}",
                            sender_id=f"u{idx + 1}",
                            timestamp=now + idx * 10,
                            text=repost_text,
                        )
                    )
                    assert hit is not None, repost_text
                    self.assertTrue(hit["triggered"], repost_text)
                    self.assertEqual(hit["match_kind"], "vector_decision")

                # 2. P0-2 & P1-3：主动核查任务入队只写短时 verification_submitted 且只更新 _group_last_verification，
                #    绝不占用 _group_last_roast，1 秒后的 B 站视频精准撞车照常触发！
                plugin._group_last_roast.clear()
                plugin._group_last_verification.clear()
                plugin._event_last_roast.clear()
                plugin._verdict_cache.clear()
                plugin._verification_times.clear()

                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="bili_orig",
                        sender_id="u1",
                        timestamp=now - 7200,
                        text="https://www.bilibili.com/video/BV1ab411c7mD",
                    )
                )
                # B 提问触发 proactive 入队（模拟 Planner 未接手、主动任务入队成功但尚未回复）
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="q_proactive",
                        sender_id="u2",
                        timestamp=now,
                        text="超炮第四季居然定档了？",
                    )
                )
                self.assertEqual(plugin._stats["proactive_checks"], 1)
                self.assertEqual(
                    plugin._verdict_cache.lookup_exact("s_group_1", "超炮第四季居然定档了？"),
                    "verification_submitted",
                )
                # 确认缓存 TTL 为短时 180s（而非 2 小时）
                bucket = plugin._verdict_cache._sessions["s_group_1"]
                entry = next(iter(bucket.values()))
                self.assertLessEqual(entry.expires_at - time.monotonic(), 185.0)
                self.assertNotIn("s_group_1", plugin._group_last_roast)

                # 1 秒后 C 重发 B 站视频：绝不被核查冷却误杀！
                url_hit = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="bili_repost",
                        sender_id="u3",
                        timestamp=now + 1,
                        text="大伙快看 https://www.bilibili.com/video/BV1ab411c7mD",
                    )
                )
                assert url_hit is not None
                self.assertTrue(url_hit["triggered"])
                self.assertEqual(url_hit["match_kind"], "url")

                # 3. P1-4：中文与英文连写“出新PV了”正确提取 pv 事件词，不误命中“制作决定”的无证据缓存
                self.assertEqual(
                    native_memory.event_conflict_tokens("超炮第四季居然制作决定了？"),
                    frozenset({"第四季", "制作决定"}),
                )
                self.assertEqual(
                    native_memory.event_conflict_tokens("超炮第四季居然出新PV了？"),
                    frozenset({"第四季", "pv"}),
                )
                cache = native_memory.EventVerdictCache(vector_threshold=0.86)
                v1 = pack_vector([1.0, 0.0, 0.0, 0.0])
                v2 = pack_vector([0.90, 0.4359, 0.0, 0.0])  # cos = 0.90 >= 0.86
                cache.put("s1", "no_public_evidence", "超炮第四季居然制作决定了？", v1, 4)
                self.assertIsNone(cache.lookup_semantic("s1", "超炮第四季居然出新PV了？", v2, 4))

                # 4. P2-5：23 小时前的原始资讯触发保护缓存时，TTL 被封顶为剩余 1 小时（绝不延长至 29 小时）
                plugin._verdict_cache.clear()
                plugin._verification_times.clear()
                plugin._group_last_roast.clear()
                plugin._group_last_verification.clear()
                ctx.call_capability = AsyncMock(
                    return_value={
                        "messages": [
                            _make_group_msg(
                                message_id="old_23h",
                                sender_id="u1",
                                timestamp=now - 23 * 3600,
                                text="超炮第四季新 PV 公开！",
                            )
                        ]
                    }
                )
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="q_at_23h",
                        sender_id="u2",
                        timestamp=now,
                        text="超炮居然出新PV了？",
                    )
                )
                # 当前时刻缓存命中，但推进 2 小时（原始资讯已过 25 小时）后必须已过期！
                mono_now = time.monotonic()
                self.assertEqual(
                    plugin._verdict_cache.lookup_exact("s_group_1", "超炮居然出新PV了？", now=mono_now),
                    "recent_followup",
                )
                self.assertIsNone(
                    plugin._verdict_cache.lookup_exact("s_group_1", "超炮居然出新PV了？", now=mono_now + 2 * 3600),
                )
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_fixed_three_pattern_triggers_and_strict_non_triggers(self) -> None:
        """只保留明确迟知 / 后知后觉 / 惊讶确认三类固定触发句式，严格放过普通追问、感叹、陈述与“的吗”问句。"""
        import json
        from unittest.mock import AsyncMock
        from _slowpoke_test_pkg import native_memory

        # 1. 三类正例必须命中
        for pos in (
            "我才知道超炮出第四季了",
            "刚发现这部动画化了",
            "原来这个已经动画化了",
            "我是不是火星了",
            "原来2.5已经完结了",
            "超炮居然都出第四季了？",
            "这个竟然已经完结了？",
            "我才发现bgm r18的内容全被ban了",
        ):
            self.assertTrue(native_memory.possible_question(pos), f"expected trigger: {pos}")

        # 2. 必须放过的反例（绝不因“已经/出了/官宣了”或普通感叹/追问频繁触发）
        for neg in (
            "超炮新PV出了？",
            "卧槽，超炮第四季！",
            "这个什么时候动画化的？",
            "听说四月播，真的假的？",
            "已经官宣了。",
            "已经动画化了？",
            "这个是公开的吗",
            "原作结局居然写的这么好",
            "GTQ今天就配信了啊",
            "o÷又砍额度了？",
            "街角还有档期问题吗",
            "官方已经宣布《某科学的超电磁炮》第四季定档明年四月开播，并公开主视觉图",
        ):
            self.assertFalse(native_memory.possible_question(neg), f"expected skip: {neg}")

        # 3. “这个是公开的吗”归入 discussion_only，绝不误入搬运库
        self.assertTrue(native_memory.discussion_only("这个是公开的吗"))

        async def _run() -> None:
            now = time.time()
            old_quote = "官方早在去年一月就宣布魔法少女新作动画化"
            ctx = _FakeNativeCtx(
                self._tmp,
                embeddings={"魔法少女": [1.0, 0.0, 0.0, 0.0]},
                frequency_adjust={"s_group_1": 0},
            )

            async def fake_cap(method: str, **kwargs: Any) -> dict[str, Any]:
                if method == "message.get_recent":
                    return {"messages": []}
                if method == "web.search":
                    q = str(kwargs.get("query") or "")
                    if "魔法少女" in q:
                        return {
                            "success": True,
                            "result": {
                                "results": [
                                    {
                                        "title": "魔法少女新作动画化公告",
                                        "url": "https://example.com/news/mg-2025",
                                        "published_at": "2025-01-10",
                                        "snippet": old_quote,
                                    }
                                ]
                            },
                        }
                    return {"success": True, "result": {"results": []}}
                return {"success": False}

            ctx.call_capability = AsyncMock(side_effect=fake_cap)
            ctx.llm.generate = AsyncMock(
                return_value={"response": json.dumps({"verified": True, "source": 1, "quote": old_quote})}
            )
            dc = _make_mock_decision_client(intent_choice="verify", prob=0.92)
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.scope.respect_zero_frequency = False
            cfg.roast.planner_first = False
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc)
            try:
                # 放过的普通追问、感叹与“这个是公开的吗”：0 Decision、0 搜索、且“这个是公开的吗”不入库
                for idx, skipped_text in enumerate(
                    ("超炮新PV出了？", "卧槽，超炮第四季！", "已经官宣了。", "这个是公开的吗", "听说四月播，真的假的？")
                ):
                    await plugin.process_group_message(
                        _make_group_msg(message_id=f"skip_{idx}", sender_id="u1", timestamp=now + idx, text=skipped_text)
                    )
                self.assertEqual(plugin._stats["intent_checks"], 0)
                summaries = [
                    r[0]
                    for r in plugin._ensure_store()
                    ._ensure_conn()
                    .execute("SELECT summary_text FROM mars_entries WHERE session_id = 's_group_1'")
                    .fetchall()
                ]
                self.assertNotIn("这个是公开的吗", summaries)

                # 命中固定迟知句式且有可靠公开证据 -> 正常公开核查并提醒
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="real_mars_1",
                        sender_id="u5",
                        timestamp=now + 30,
                        text="刚发现魔法少女新作动画化了",
                    )
                )
                self.assertEqual(plugin._stats["intent_checks"], 1)
                self.assertEqual(len(ctx.sent_hybrids), 1)
                self.assertIn("https://example.com/news/mg-2025", str(ctx.sent_hybrids[0]))
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_p1_fixes_news_share_routing_planner_timing_and_fast_followup(self) -> None:
        """回归验证 4 项 P1 修复：去除 _RUMOR、纯文字官宣分流/迟知优先、Planner 两种回调时序一致性、快路径触发词。"""
        from unittest.mock import AsyncMock
        from _slowpoke_test_pkg import native_memory

        # 1. 无 _RUMOR 专用正则，且官宣正文（含句尾感叹词/辟谣传闻）不误拦、迟知前缀不被官宣规则反抢
        self.assertFalse(hasattr(native_memory, "_RUMOR"))
        self.assertTrue(native_memory.looks_like_news_share("官方已经宣布《超炮》第四季定档明年四月了啊"))
        self.assertTrue(native_memory.looks_like_news_share("官方已经宣布《超炮》第四季定档明年四月，并辟谣延期传闻"))
        self.assertFalse(native_memory.looks_like_news_share("我才知道《超炮》官方已经宣布第四季定档明年四月了"))
        self.assertTrue(native_memory.possible_question("我才知道《超炮》官方已经宣布第四季定档明年四月了"))

        # 2. 零模型快路径覆盖才听说/才看到/刚发现/才得知，且忽略带尾随空格的问句
        self.assertEqual(native_memory.find_followed_announcement_index("我才听说某番定档了", ["某番定档"]), 0)
        self.assertEqual(native_memory.find_followed_announcement_index("我才看到三体动画化了", ["三体动画化了"]), 0)
        self.assertEqual(native_memory.find_followed_announcement_index("我刚发现超炮出第三季了", ["超炮出第三季"]), 0)
        self.assertEqual(native_memory.find_followed_announcement_index("我才得知某作完结了", ["某作完结了"]), 0)
        self.assertIsNone(native_memory.find_followed_announcement_index("我才知道某番定档了", ["某番定档了吗? "]))

        async def _run() -> None:
            now = time.time()
            embeddings = {
                "超炮": [1.0, 0.0, 0.0, 0.0],
                "某科学的超电磁炮": [1.0, 0.0, 0.0, 0.0],
                "星际": [0.0, 1.0, 0.0, 0.0],
                "科幻小说": [0.0, 0.0, 1.0, 0.0],
            }
            ctx = _FakeNativeCtx(self._tmp, embeddings=embeddings)
            ctx.call_capability = AsyncMock(return_value={"success": True, "messages": []})
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.roast.planner_first = False
            plugin = self._build_plugin(
                ctx,
                cfg=cfg,
                decision_client=_make_mock_decision_client(
                    intent_router=lambda data: (
                        ("recent_followup", 0.93) if data.get("recent_events_24h") else ("verify", 0.92)
                    )
                ),
            )
            try:
                # 3. 含句尾感叹词 / “辟谣延期传闻”的纯文字官宣搬运照常撞车，不被 discussion_only 或 _RUMOR 丢弃
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="orig_ra",
                        sender_id="u1",
                        timestamp=now - 7200,
                        text="官方已经宣布《超炮》第四季定档明年四月开播",
                    )
                )
                for idx, repost_text in enumerate(
                    (
                        "官方已经宣布《超炮》第四季定档明年四月了啊",
                        "官方已经宣布《超炮》第四季定档明年四月，并辟谣延期传闻",
                    ),
                    start=1,
                ):
                    plugin._group_last_roast.clear()
                    plugin._event_last_roast.clear()
                    hit = await plugin.process_group_message(
                        _make_group_msg(
                            message_id=f"ra_repost_{idx}",
                            sender_id=f"u{idx + 1}",
                            timestamp=now + idx * 10,
                            text=repost_text,
                        )
                    )
                    assert hit is not None, repost_text
                    self.assertTrue(hit["triggered"], repost_text)

                # 4. 迟知前缀 + 官宣正文走公开核查路径，不走搬运撞车
                plugin._group_last_roast.clear()
                plugin._group_last_verification.clear()
                plugin._verdict_cache.clear()
                plugin._verification_times.clear()
                ctx.sent_hybrids.clear()
                # 4a. 本群 2 小时前发过的超炮：走迟知路径并命中 24h 跟问保护，不触发搬运吐槽
                hit_late_recent = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="late_prefix_recent",
                        sender_id="u9",
                        timestamp=now + 50,
                        text="我才知道《超炮》官方已经宣布第四季定档明年四月了",
                    )
                )
                self.assertIsNone(hit_late_recent)
                self.assertEqual(plugin._stats["skipped_cooldown"], 1)
                self.assertFalse(ctx.sent_hybrids)

                # 4b. 本群 24h 未发过的官宣内容：走迟知意图判定与核查入队，而非搬运入库
                hit_late_old = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="late_prefix_old",
                        sender_id="u9",
                        timestamp=now + 60,
                        text="我才知道《星际》官方已经宣布第二季定档明年秋季了",
                    )
                )
                self.assertIsNone(hit_late_old)
                self.assertEqual(plugin._stats["intent_checks"], 2)
                self.assertEqual(plugin._stats["proactive_checks"], 1)

                # 5. Planner 两种回调时序（先发“不知道呢”再恢复核查 vs 先完成提交再收回调）行为一致：
                #    均只写 180s verification_submitted，且绝不占用 _group_last_roast 搬运冷却
                for order_name, deliver_first in (("submit_then_deliver", False), ("deliver_then_submit", True)):
                    plugin._group_last_roast.clear()
                    plugin._group_last_verification.clear()
                    plugin._verdict_cache.clear()
                    plugin._verification_times.clear()
                    mid = f"q_{order_name}"
                    q_text = "我才知道某科幻小说要动画化了"
                    msg = _make_group_msg(message_id=mid, sender_id="u5", timestamp=now + 100, text=q_text)

                    task = plugin._dispatch(msg)
                    # 等 _verify_public 设置好 turn.note 并进入等待
                    for _ in range(50):
                        turn = plugin._turns.get(("s_group_1", mid))
                        if turn is not None and turn.note:
                            break
                        await asyncio.sleep(0.01)

                    await plugin.on_planner_before_request(
                        items=[{"item_type": "UserMessageItem", "parts": [{"type": "text", "text": f"[{mid}] {q_text}"}]}],
                        session_id="s_group_1",
                        tool_definitions=[{"function": {"name": "reply"}}],
                    )
                    if deliver_first:
                        await plugin.on_delivery(
                            message={"session_id": "s_group_1", "reply_to": mid, "processed_plain_text": "不知道呢"},
                            sent=True,
                            reply_message_id=mid,
                        )
                        await asyncio.wait_for(task, 2)
                    else:
                        await asyncio.wait_for(task, 2)
                        await plugin.on_delivery(
                            message={"session_id": "s_group_1", "reply_to": mid, "processed_plain_text": "不知道呢"},
                            sent=True,
                            reply_message_id=mid,
                        )

                    self.assertEqual(
                        plugin._verdict_cache.lookup_exact("s_group_1", q_text),
                        "verification_submitted",
                        order_name,
                    )
                    bucket = plugin._verdict_cache._sessions["s_group_1"]
                    entry = next(iter(bucket.values()))
                    self.assertLessEqual(entry.expires_at - time.monotonic(), 185.0, order_name)
                    self.assertNotIn("s_group_1", plugin._group_last_roast, order_name)
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_24h_semantic_ttl_bound_by_matched_event_and_tightened_patterns(self) -> None:
        """回归验证：24h 双候选语义保护永不越界（matched_event 精准绑定 + 无该字段时最早时间兜底 + context 封顶）及迟知正则防误触。"""
        from unittest.mock import AsyncMock
        import json
        from _slowpoke_test_pkg import native_memory

        # 1. P2 误触发拦截 + 正例保持
        for neg in (
            "原来的版本还能用吗？",
            "原来如此！",
            "原来是这样！",
            "我原来以为明天才出",
            "居然这么好吃！",
            "居然这么贵！",
        ):
            self.assertFalse(native_memory.possible_question(neg), f"expected skip: {neg}")
        for pos in (
            "我才知道某某动画化了",
            "原来这个已经动画化了",
            "原来2.5已经完结了",
            "超炮居然出新PV了！",
            "炮姐居然四月播？",
        ):
            self.assertTrue(native_memory.possible_question(pos), f"expected trigger: {pos}")

        async def _run() -> None:
            now = time.time()
            # 构造双候选：e1 为 23h50m 前的第四季定档，e2 为 1h 前的剧场版新 PV，向量均高相似
            embeddings = {
                "第四季定档": [1.0, 0.0, 0.0, 0.0],
                "剧场版": [0.95, 0.3122, 0.0, 0.0],
            }
            question = "我才知道超炮第四季定档了"

            async def run_case(
                case_name: str,
                *,
                matched_event_router: Any = None,
                with_events: bool = True,
                context_msgs: list[dict[str, Any]] | None = None,
            ) -> float:
                case_dir = self._tmp / case_name
                case_dir.mkdir(parents=True, exist_ok=True)
                ctx = _FakeNativeCtx(case_dir, embeddings=embeddings)
                ctx.call_capability = AsyncMock(return_value={"success": True, "messages": context_msgs or [
                    _make_group_msg(message_id="chat", timestamp=now-5, text="其他作品的新预告公开")
                ]})
                cfg = MarsDetectorConfig()
                cfg.scope.mode = "all"
                cfg.roast.planner_first = False
                captured: list[dict[str, Any]] = []
                plugin = self._build_plugin(
                    ctx,
                    cfg=cfg,
                    decision_client=_make_mock_decision_client(
                        captured=captured,
                        intent_choice="recent_followup",
                        prob=0.93,
                        matched_event_router=matched_event_router,
                    ),
                )
                try:
                    if with_events:
                        await plugin.process_group_message(
                            _make_group_msg(
                                message_id="ev_old_23h50m",
                                sender_id="u1",
                                timestamp=now - (23 * 3600 + 50 * 60),
                                text="官方宣布某科学的超电磁炮第四季定档明年四月开播",
                            ),
                            index_only=True,
                        )
                        await plugin.process_group_message(
                            _make_group_msg(
                                message_id="ev_new_1h",
                                sender_id="u2",
                                timestamp=now - 3600,
                                text="官方宣布某科学的超电磁炮剧场版最新宣传片公布" + "宣传片画面描述。" * 16 + "明年上映",
                            ),
                            index_only=True,
                        )
                    mono_before = time.monotonic()
                    await plugin.process_group_message(
                        _make_group_msg(
                            message_id="q_dual",
                            sender_id="u3",
                            timestamp=now,
                                text=question,
                        )
                    )
                    self.assertEqual(plugin._stats["skipped_cooldown"], 1)
                    if with_events:
                        self.assertIn("matched_event", captured[0]["body"]["questions"])
                    else:
                        self.assertNotIn("recent_events_24h", captured[0]["body"]["input"])
                    payload = json.loads(captured[0]["body"]["input"])
                    self.assertEqual(len(payload["context"]), 0 if with_events else 1)
                    if with_events:
                        promo = next(e["summary"] for e in payload["recent_events_24h"] if "剧场版" in e["summary"])
                        self.assertEqual(len(promo), 120)
                        self.assertTrue(promo.endswith("明年上映"))
                        rows = plugin._ensure_store().recent_dated_summaries("s_group_1", now-86400, now, "q_dual")
                        self.assertIn("宣传片画面描述。" * 16, rows[-1][1])
                    bucket = plugin._verdict_cache._sessions["s_group_1"]
                    entry = next(iter(bucket.values()))
                    return entry.expires_at - mono_before
                finally:
                    await plugin.on_unload()

            # Case A：Decision 未返回 matched_event（兼容旧 mock / 缺省响应）-> 保守取最早时间戳，严格 <= 10 分钟
            ttl_fallback = await run_case("fallback", matched_event_router=None)
            self.assertLessEqual(ttl_fallback, 605.0)
            self.assertGreaterEqual(ttl_fallback, 540.0)

            # Case B：Decision 精准选中 23h50m 前那条（第四季定档）-> 剩余 10 分钟
            def pick_by_keyword(keyword: str):
                def _pick(payload: dict[str, Any]) -> str:
                    for ev in payload.get("recent_events_24h") or []:
                        if keyword in ev.get("summary", ""):
                            return str(ev.get("event_id") or "")
                    return ""
                return _pick

            ttl_exact_old = await run_case("exact_old", matched_event_router=pick_by_keyword("第四季定档"))
            self.assertLessEqual(ttl_exact_old, 605.0)
            self.assertGreaterEqual(ttl_exact_old, 540.0)

            # Case C：Decision 精准选中 1h 前那条（剧场版）-> 保留完整 6 小时保护，不无谓缩短
            ttl_exact_new = await run_case("exact_new", matched_event_router=pick_by_keyword("剧场版"))
            self.assertGreater(ttl_exact_new, 5 * 3600)
            self.assertLessEqual(ttl_exact_new, 6 * 3600 + 5.0)

            # Case D：无向量事件、仅靠 23h50m 前的 context 命中 recent_followup -> 同样封顶为剩余 10 分钟
            ttl_context_only = await run_case(
                "context_only",
                with_events=False,
                context_msgs=[
                    _make_group_msg(
                        message_id="ctx_23h50m",
                        sender_id="u1",
                        timestamp=now - (23 * 3600 + 50 * 60),
                        text="某科学的超电磁炮新一季官宣明年四月开播",
                    )
                ],
            )
            self.assertLessEqual(ttl_context_only, 605.0)
            self.assertGreaterEqual(ttl_context_only, 540.0)

        asyncio.run(_run())

    def test_followup_hold_cancels_question_and_commentary_but_roasts_silent_repost(self) -> None:
        """回归验证：纯图/带图/链接命中先挂起，同发送者追问或感慨撤警、图文混发走意图判断、无追话到期照常出警。"""
        import json

        async def _run() -> None:
            t0 = 1_700_000_000.0
            h_grid = "a1" * 32
            h_grid_vlm = "b2" * 32
            h_same = "c3" * 32
            image_rows = {
                h_grid: {
                    "image_hash": h_grid,
                    "vlm_processed": True,
                    "is_banned": False,
                    "description": "【截图】@SSSS_PROJECT NEXT GRIDMAN PROJECT 制作决定PV公开，监督冈本，动画制作TriF工作室",
                },
                h_grid_vlm: {
                    "image_hash": h_grid_vlm,
                    "vlm_processed": False,
                    "is_banned": False,
                    "description": "",
                },
                h_same: {
                    "image_hash": h_same,
                    "vlm_processed": True,
                    "is_banned": False,
                    "description": "【截图】《电光超人古立特》新作制作阵容公开",
                },
            }
            embeddings = {
                "NEXT GRIDMAN PROJECT": [1.0, 0.0, 0.0, 0.0],
                "TriF工作室": [0.96, 0.28, 0.0, 0.0],
            }
            ctx = _FakeNativeCtx(self._tmp, image_rows=image_rows, embeddings=embeddings)
            captured: list[dict[str, Any]] = []

            def mars_router(payload: dict[str, Any]) -> tuple[str, float]:
                cur = payload.get("current") or {}
                followups = cur.get("followup_texts") or []
                sender_txt = str(cur.get("sender_text") or "")
                joined = sender_txt + " " + " ".join(followups)
                if "扳机社" in joined or "悬" in joined:
                    return ("same_topic_discussion", 0.94)
                return ("same_news_or_meme", 0.92)

            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.roast.planner_first = False
            cfg.roast.followup_hold_seconds = 0.28
            cfg.roast.group_cooldown_seconds = 10
            cfg.detection.image_wait_seconds = 0.35
            cfg.decision.verify_deterministic_hits = False
            dc = _make_mock_decision_client(captured=captured, mars_router=mars_router)
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc, disable_hold=False)
            try:
                # 历史源消息 1：文字版 NEXT GRIDMAN PROJECT
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="orig_grid_text",
                        sender_id="u_origin",
                        sender_name="andI",
                        timestamp=t0,
                        text="「NEXT GRIDMAN PROJECT」制作決定PV公開 STAFF 监督冈本 TriF工作室",
                    ),
                    index_only=True,
                )
                # 历史源消息 2：原图 h_same
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="orig_same_img",
                        sender_id="u_origin",
                        sender_name="andI",
                        timestamp=t0,
                        image_items=[{"hash": h_same}],
                    ),
                    index_only=True,
                )

                # Case 1：裸图命中后挂起，同一发送者 0.04s 后追问“人设是谁” -> 立即撤警不出警，不追加 Decision 调用
                captured.clear()
                ctx.sent_hybrids.clear()
                t_img1 = asyncio.create_task(
                    plugin.process_group_message(
                        _make_group_msg(
                            message_id="m_img_ask",
                            sender_id="u_silver",
                            sender_name="银梦杀手",
                            timestamp=t0 + 7200,
                            image_items=[{"hash": h_grid}],
                        )
                    )
                )
                await asyncio.sleep(0.04)
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_ask_1",
                        sender_id="u_silver",
                        sender_name="银梦杀手",
                        timestamp=t0 + 7211,
                        text="人设是谁",
                    )
                )
                res_ask = await asyncio.wait_for(t_img1, 1.0)
                assert res_ask is not None
                self.assertFalse(res_ask["triggered"])
                self.assertEqual(res_ask["reason"], "non_share_intent")
                self.assertEqual(len(ctx.sent_hybrids), 0)
                # 先挂起再精判：追问直接命中细节提问快路径撤警，全程 0 次 Decision 调用
                self.assertEqual(len(captured), 0)

                # Case 2：复现真实 22:59:01 / 22:59:12 竞态 —— 裸图尚在等待 VLM 识图时，追问“人设是谁”已先到达
                captured.clear()
                t_img2 = asyncio.create_task(
                    plugin.process_group_message(
                        _make_group_msg(
                            message_id="m_img_vlm_race",
                            sender_id="u_silver",
                            sender_name="银梦杀手",
                            timestamp=t0 + 7300,
                            image_items=[{"hash": h_grid_vlm}],
                        )
                    )
                )
                await asyncio.sleep(0.03)
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_ask_race",
                        sender_id="u_silver",
                        sender_name="银梦杀手",
                        timestamp=t0 + 7311,
                        text="人设是谁",
                    )
                )
                await asyncio.sleep(0.03)
                ctx.image_rows[h_grid_vlm]["vlm_processed"] = True
                ctx.image_rows[h_grid_vlm]["description"] = (
                    "【截图】@SSSS_PROJECT NEXT GRIDMAN PROJECT 制作决定PV公开，监督冈本，动画制作TriF工作室"
                )
                res_race = await asyncio.wait_for(t_img2, 1.5)
                assert res_race is not None
                self.assertFalse(res_race["triggered"])
                self.assertEqual(res_race["reason"], "non_share_intent")
                self.assertEqual(len(captured), 0)
                self.assertEqual(len(ctx.sent_hybrids), 0)

                # Case 3：裸图命中后同一发送者连发两句感慨（“我丢” + “可惜不是扳机社了”）-> 合并送 Decision 复判后撤警
                captured.clear()
                t_img3 = asyncio.create_task(
                    plugin.process_group_message(
                        _make_group_msg(
                            message_id="m_img_comment",
                            sender_id="u_comment",
                            sender_name="路人甲",
                            timestamp=t0 + 7400,
                            image_items=[{"hash": h_grid}],
                        )
                    )
                )
                await asyncio.sleep(0.03)
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_c1",
                        sender_id="u_comment",
                        sender_name="路人甲",
                        timestamp=t0 + 7404,
                        text="我丢",
                    )
                )
                await asyncio.sleep(0.03)
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_c2",
                        sender_id="u_comment",
                        sender_name="路人甲",
                        timestamp=t0 + 7409,
                        text="可惜不是扳机社了",
                    )
                )
                res_comment = await asyncio.wait_for(t_img3, 1.5)
                assert res_comment is not None
                self.assertFalse(res_comment["triggered"])
                self.assertEqual(res_comment["reason"], "non_share_intent")
                self.assertEqual(res_comment["label"], "same_topic_discussion")
                # 先挂起收齐两句感慨后统一精判，全程仅 1 次 Decision 调用（非挂起前+挂起后 2 次）
                self.assertEqual(len(captured), 1)
                recheck_payload = json.loads(captured[-1]["body"]["input"])
                self.assertEqual(recheck_payload["current"]["followup_texts"], ["我丢", "可惜不是扳机社了"])
                self.assertEqual(len(ctx.sent_hybrids), 0)

                # Case 4：同一条消息图文混发命中 L0 确定性 image_hash（即使 verify_deterministic_hits=False）
                # 4a. 配文“人设是谁” -> 快路径直接撤警
                captured.clear()
                res_inline_q = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_inline_q",
                        sender_id="u_inline",
                        timestamp=t0 + 7500,
                        text="人设是谁",
                        image_items=[{"hash": h_same}],
                    )
                )
                assert res_inline_q is not None
                self.assertFalse(res_inline_q["triggered"])
                self.assertEqual(res_inline_q["reason"], "non_share_intent")
                self.assertEqual(len(captured), 0)

                # 4b. 配文感慨“可惜不是扳机社了，感觉有点悬” -> 送 Decision 带 sender_text 复判后撤警
                res_inline_c = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_inline_c",
                        sender_id="u_inline",
                        timestamp=t0 + 7510,
                        text="可惜不是扳机社了，感觉有点悬",
                        image_items=[{"hash": h_same}],
                    )
                )
                assert res_inline_c is not None
                self.assertFalse(res_inline_c["triggered"])
                self.assertEqual(res_inline_c["reason"], "non_share_intent")
                self.assertEqual(len(captured), 1)
                self.assertIn("可惜不是扳机社了", json.loads(captured[0]["body"]["input"])["current"]["sender_text"])
                self.assertEqual(len(ctx.sent_hybrids), 0)

                # Case 5：裸图命中后挂起，期间只有【其他群友】发言“人设是谁”，发送者本人始终沉默 -> 到期照常出警！
                t_img5 = asyncio.create_task(
                    plugin.process_group_message(
                        _make_group_msg(
                            message_id="m_img_silent",
                            sender_id="u_silent",
                            sender_name="纯搬运工",
                            timestamp=t0 + 7600,
                            image_items=[{"hash": h_same}],
                        )
                    )
                )
                await asyncio.sleep(0.04)
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_other_user_q",
                        sender_id="u_bystander",
                        sender_name="旁观者",
                        timestamp=t0 + 7605,
                        text="人设是谁",
                    )
                )
                res_silent = await asyncio.wait_for(t_img5, 1.5)
                assert res_silent is not None
                self.assertTrue(res_silent["triggered"])
                self.assertEqual(res_silent["match_kind"], "image_hash")
                self.assertEqual(len(ctx.sent_hybrids), 1)
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_persistent_event_dedup_survives_restart_and_supports_timed_expiry(self) -> None:
        """回归验证：同事件去重持久化落库（重启不丢、event_dedup_seconds=0 只出一次警、正数按时过期、prune 同步清理）。"""

        async def _run() -> None:
            t0 = 1_700_000_000.0
            url = "https://www.bilibili.com/video/BV1ab411c7mD"
            ctx1 = _FakeNativeCtx(self._tmp)
            cfg1 = MarsDetectorConfig()
            cfg1.scope.mode = "all"
            cfg1.roast.planner_first = False
            cfg1.roast.group_cooldown_seconds = 10
            cfg1.roast.event_dedup_seconds = 0  # 同事件永久只出警一次
            plugin1 = self._build_plugin(ctx1, cfg=cfg1)
            try:
                await plugin1.on_load()
                await plugin1.process_group_message(
                    _make_group_msg(message_id="m_orig", sender_id="u1", timestamp=t0, text=url),
                    index_only=True,
                )
                # 第 1 次撞车：正常出警
                first_hit = await plugin1.process_group_message(
                    _make_group_msg(message_id="m_rep1", sender_id="u2", timestamp=t0 + 7200, text=url)
                )
                assert first_hit is not None
                self.assertTrue(first_hit["triggered"])

                # 群冷却清零后，同进程 2 小时后再撞同一历史原消息 -> 被 event_dedup 拦截
                plugin1._group_last_roast.clear()
                second_hit = await plugin1.process_group_message(
                    _make_group_msg(message_id="m_rep2", sender_id="u3", timestamp=t0 + 14400, text=url)
                )
                assert second_hit is not None
                self.assertFalse(second_hit["triggered"])
                self.assertEqual(second_hit["reason"], "event_dedup")
            finally:
                await plugin1.on_unload()

            # 模拟重启：全新 MarsDetectorPlugin 实例打开同一 SQLite 目录
            ctx2 = _FakeNativeCtx(self._tmp)
            cfg2 = MarsDetectorConfig()
            cfg2.scope.mode = "all"
            cfg2.roast.planner_first = False
            cfg2.roast.event_dedup_seconds = 0
            plugin2 = self._build_plugin(ctx2, cfg=cfg2)
            try:
                await plugin2.on_load()
                after_restart = await plugin2.process_group_message(
                    _make_group_msg(message_id="m_rep3", sender_id="u4", timestamp=t0 + 21600, text=url)
                )
                assert after_restart is not None
                self.assertFalse(after_restart["triggered"])
                self.assertEqual(after_restart["reason"], "event_dedup")
                self.assertEqual(len(ctx2.sent_hybrids), 0)

                # 切换为有限时间 event_dedup_seconds=60，并把已记录时间拨回 120 秒前 -> 过期后允许再次出警
                cfg2.roast.event_dedup_seconds = 60
                for key in list(plugin2._event_last_roast.keys()):
                    plugin2._event_last_roast[key] = time.time() - 120.0
                after_expiry = await plugin2.process_group_message(
                    _make_group_msg(message_id="m_rep4", sender_id="u5", timestamp=t0 + 28800, text=url)
                )
                assert after_expiry is not None
                self.assertTrue(after_expiry["triggered"])

                # prune_session 清理过期原消息时同步清理 mars_roasted_events
                store = plugin2._ensure_store()
                self.assertGreaterEqual(len(store.load_roasted_events()), 1)
                store.prune_session("s_group_1", max_age_seconds=60.0, max_records=100, now=t0 + 100000)
                self.assertEqual(store.load_roasted_events(), [])
            finally:
                await plugin2.on_unload()

        asyncio.run(_run())

    def test_roaster_time_guard_and_forward_shitpost_immediate_detection(self) -> None:
        """回归验证：吐槽禁编「半年前」允许「几百年前」；合并转发首转入库不出警、重复搬屎跳过最小间隔与挂起立刻出警、正常转发不误伤。"""
        from _slowpoke_test_pkg.features import extract_forward_digest
        from _slowpoke_test_pkg.roaster import MarsFactCard, MarsRoaster, PersonaSnapshot, build_template_fallback

        # 1. Roaster 提示词约束：禁止把真实小时差编成“半年前”，允许明显夸张“几百年前”，且搬屎附带重复搬屎罪名
        roaster = MarsRoaster()
        persona = PersonaSnapshot(nickname="洁米氖", personality="嘴毒猫娘", reply_style="简短")
        normal_msgs = roaster.build_messages(
            persona,
            MarsFactCard(
                current_sender="ChiHo",
                origin_sender="ChiHo",
                elapsed_seconds=14 * 3600 + 32 * 60,
                match_kind="vector_decision",
                current_summary="欧洛斯公主祭",
                origin_summary="欧洛斯公告图",
                same_sender=True,
            ),
        )
        self.assertIn("半年前", normal_msgs[0]["content"])
        self.assertIn("几百年前", normal_msgs[0]["content"])
        self.assertIn("14 小时 32 分钟前", normal_msgs[1]["content"])

        shitpost_fact = MarsFactCard(
            current_sender="乙",
            origin_sender="甲",
            elapsed_seconds=30.0,
            match_kind="forward_shitpost",
            current_summary="【合并转发(3条)】外群逆天暴论",
            origin_summary="【合并转发(3条)】外群逆天暴论",
        )
        shitpost_msgs = roaster.build_messages(persona, shitpost_fact)
        self.assertIn("搬屎", shitpost_msgs[0]["content"])
        self.assertIn("搬屎", shitpost_msgs[1]["content"])
        self.assertIn("搬屎", build_template_fallback(shitpost_fact))

        # 2. 合并转发指纹提取：不同 message_id/群名片产出一致指纹，纯 [xml] 噪点被过滤
        shitpost_nodes_a = [
            {
                "user_id": "101",
                "user_nickname": "外群懂哥",
                "user_cardname": "懂哥A",
                "message_id": "f_1",
                "content": [{"type": "text", "data": "我宣布所有画师全都不如AI，动画业界明天就该倒闭"}],
            },
            {
                "user_id": "102",
                "user_nickname": "对线老哥",
                "user_cardname": None,
                "message_id": "f_2",
                "content": [{"type": "text", "data": "你这逆天暴论发贴吧都要被挂三天，纯属钓鱼引战"}],
            },
            {
                "user_id": "101",
                "user_nickname": "外群懂哥",
                "user_cardname": "懂哥A",
                "message_id": "f_3",
                "content": [{"type": "text", "data": "急了急了，反正你们全是低能结晶粉"}],
            },
        ]
        shitpost_nodes_same_other_meta = [
            {
                "user_id": None,
                "user_nickname": "外群懂哥",
                "user_cardname": "换了名片",
                "message_id": "f_901",
                "content": [{"type": "text", "data": "我宣布所有画师全都不如AI，动画业界明天就该倒闭"}],
            },
            {
                "user_id": None,
                "user_nickname": "对线老哥",
                "user_cardname": None,
                "message_id": "f_902",
                "content": [{"type": "text", "data": "你这逆天暴论发贴吧都要被挂三天，纯属钓鱼引战"}],
            },
            {
                "user_id": None,
                "user_nickname": "外群懂哥",
                "user_cardname": "换了名片",
                "message_id": "f_903",
                "content": [{"type": "text", "data": "急了急了，反正你们全是低能结晶粉"}],
            },
        ]
        d1 = extract_forward_digest(_make_group_msg(forward_nodes=shitpost_nodes_a))
        d2 = extract_forward_digest(_make_group_msg(forward_nodes=shitpost_nodes_same_other_meta))
        assert d1 is not None and d2 is not None
        self.assertEqual(d1.fingerprint, d2.fingerprint)
        self.assertEqual(len(d1.node_hashes), 3)
        self.assertIsNone(
            extract_forward_digest(
                _make_group_msg(
                    forward_nodes=[{"user_nickname": "x", "message_id": "1", "content": [{"type": "text", "data": "[xml]"}]}]
                )
            )
        )

        # 3. 端到端管道：首次转发不出警 -> 30秒后高重合度重复搬屎跳过 min_age 与 5s 挂起立刻出警 -> 正常榜单转发不触发搬屎
        async def _run() -> None:
            t0 = 1_700_000_000.0
            ctx = _FakeNativeCtx(
                self._tmp,
                embeddings={
                    "逆天暴论": [1.0, 0.0, 0.0, 0.0],
                    "作画昨日得分榜": [0.0, 1.0, 0.0, 0.0],
                    "传出去": [0.0, 0.0, 1.0, 0.0],
                },
            )
            captured: list[dict[str, Any]] = []

            def shitpost_router(payload: dict[str, Any]) -> tuple[str, float]:
                text = str(payload.get("forward_chat_log") or "")
                if "逆天暴论" in text or "结晶粉" in text:
                    return ("shitpost", 0.96)
                return ("normal_share", 0.95)

            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.detection.min_age_minutes = 30.0
            cfg.roast.planner_first = False
            cfg.roast.followup_hold_seconds = 5.0
            cfg.roast.group_cooldown_seconds = 10
            cfg.roast.event_dedup_seconds = 0
            dc = _make_mock_decision_client(captured=captured, shitpost_router=shitpost_router)
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc, disable_hold=False)
            try:
                # 3a. 首次转发搬屎聊天记录：只入库不出警，不触发 shitpost Decision
                first_res = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="fwd_sp_1",
                        sender_id="u1",
                        sender_name="甲",
                        timestamp=t0,
                        forward_nodes=shitpost_nodes_a,
                    )
                )
                self.assertIsNone(first_res)
                self.assertEqual(len(captured), 0)
                self.assertEqual(len(ctx.sent_hybrids), 0)

                # 3b. 仅 30 秒后，另一人少截 1 条（2/3 重合）再次转发同一段搬屎记录 -> 跳过 30 分钟最小间隔与 5s 挂起，立刻出警！
                t_start = time.monotonic()
                second_res = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="fwd_sp_2",
                        sender_id="u2",
                        sender_name="乙",
                        timestamp=t0 + 30.0,
                        forward_nodes=shitpost_nodes_same_other_meta[:2],
                    )
                )
                elapsed_wall = time.monotonic() - t_start
                assert second_res is not None
                self.assertTrue(second_res["triggered"])
                self.assertEqual(second_res["match_kind"], "forward_shitpost")
                self.assertLess(elapsed_wall, 1.5, "重复搬屎必须跳过 5 秒挂起窗口立刻出警")
                self.assertEqual(plugin._stats["forward_shitpost_hits"], 1)
                self.assertEqual(plugin._stats["l2_decision_calls"], len(captured))
                self.assertIn("搬屎", str(ctx.llm_generate_calls[-1]["prompt"]))

                # 3c. 第三人再转同一段搬屎记录 -> 仍受持久化 event_dedup 保护，不重复刷屏
                plugin._group_last_roast.clear()
                third_res = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="fwd_sp_3",
                        sender_id="u3",
                        sender_name="丙",
                        timestamp=t0 + 90.0,
                        forward_nodes=shitpost_nodes_same_other_meta,
                    )
                )
                assert third_res is not None
                self.assertFalse(third_res["triggered"])
                self.assertEqual(third_res["reason"], "event_dedup")

                # 3d. 正常资料/榜单合并转发：30 秒内重发被 Decision 判为 normal_share -> 不触发立刻出警；2 小时后重发走常规流程（可被追问撤警）
                normal_nodes = [
                    {
                        "user_id": "201",
                        "user_nickname": "作画搬运",
                        "message_id": "n_1",
                        "content": [{"type": "text", "data": "【作画昨日得分榜】第1名 作品：某动画 原画：张三 编号：#325344"}],
                    },
                    {
                        "user_id": "201",
                        "user_nickname": "作画搬运",
                        "message_id": "n_2",
                        "content": [{"type": "text", "data": "【作画昨日得分榜】第2名 作品：某动画2 原画：李四 编号：#325345"}],
                    },
                ]
                plugin._group_last_roast.clear()
                self.assertIsNone(
                    await plugin.process_group_message(
                        _make_group_msg(
                            message_id="fwd_norm_1",
                            sender_id="u1",
                            timestamp=t0 + 200.0,
                            forward_nodes=normal_nodes,
                        )
                    )
                )
                # 30 秒后重发正常榜单：非搬屎且未满 30 分钟 -> 不出警
                self.assertIsNone(
                    await plugin.process_group_message(
                        _make_group_msg(
                            message_id="fwd_norm_2",
                            sender_id="u2",
                            timestamp=t0 + 230.0,
                            forward_nodes=normal_nodes,
                        )
                    )
                )
                # 2 小时后重发正常榜单，且 0.05s 后追问“第1名原画是谁” -> 走常规挂起窗口并撤警
                cfg.roast.followup_hold_seconds = 0.25
                t_norm = asyncio.create_task(
                    plugin.process_group_message(
                        _make_group_msg(
                            message_id="fwd_norm_3",
                            sender_id="u4",
                            timestamp=t0 + 7500.0,
                            forward_nodes=normal_nodes,
                        )
                    )
                )
                await asyncio.sleep(0.04)
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="fwd_norm_3_q",
                        sender_id="u4",
                        timestamp=t0 + 7505.0,
                        text="第1名原画是谁",
                    )
                )
                norm_res = await asyncio.wait_for(t_norm, 1.5)
                assert norm_res is not None
                self.assertFalse(norm_res["triggered"])
                self.assertEqual(norm_res["reason"], "non_share_intent")

                # 3e. 复现真实套娃折叠场景：首条 27 条嵌套合并转发含内嵌图 VLM 描述 + 末尾外层长句；
                #     19 分钟后次条内层被客户端折成 [xml] 只剩末尾长句 -> 仍精准命中 forward_overlap 并带历史摘要进搬屎判定立刻出警
                nested_inner = [
                    {
                        "user_nickname": "QQ用户",
                        "message_id": "in_0",
                        "content": [{"type": "image", "hash": "f" * 64, "data": "【截图】2018年旧榜单排名截图"}],
                    },
                    *[
                        {
                            "user_nickname": "QQ用户",
                            "message_id": f"in_{i}",
                            "content": [{"type": "text", "data": f"外群起哄水话第{i}条凑数内容"}],
                        }
                        for i in range(1, 26)
                    ],
                    {
                        "user_nickname": "QQ用户",
                        "message_id": "in_26",
                        "content": [{"type": "text", "data": "其他群的小伙伴你们好"}],
                    },
                ]
                nested_outer = [
                    {
                        "user_nickname": "QQ用户",
                        "message_id": "out_wrap",
                        "content": [{"type": "forward", "data": nested_inner}],
                    },
                    {
                        "user_nickname": "QQ用户",
                        "message_id": "out_1",
                        "content": [{"type": "text", "data": "传出去 pcr实装了羊之后日区排名跃升68名力压fgo登顶"}],
                    },
                ]
                collapsed_xml_outer = [
                    {
                        "user_nickname": "Aesc。",
                        "message_id": "c_0",
                        "content": [{"type": "text", "data": "[xml]"}],
                    },
                    {
                        "user_nickname": "Aesc。",
                        "message_id": "c_1",
                        "content": [{"type": "text", "data": "传出去 pcr实装了羊之后日区排名跃升68名力压fgo登顶"}],
                    },
                ]
                d_nested = extract_forward_digest(_make_group_msg(forward_nodes=nested_outer))
                assert d_nested is not None
                self.assertIn("2018年旧榜单排名截图", d_nested.analysis_text)
                self.assertIn("其他群的小伙伴你们好", d_nested.analysis_text)
                self.assertIn("传出去 pcr实装了羊", d_nested.analysis_text)

                plugin._group_last_roast.clear()
                captured.clear()
                cfg.roast.followup_hold_seconds = 5.0
                self.assertIsNone(
                    await plugin.process_group_message(
                        _make_group_msg(
                            message_id="fwd_nested_1",
                            sender_id="u1",
                            timestamp=t0 + 10000.0,
                            forward_nodes=nested_outer,
                        )
                    )
                )
                # 让 mock shitpost_router 对“传出去”判为搬屎
                orig_router = dc
                dc2 = _make_mock_decision_client(
                    captured=captured,
                    shitpost_router=lambda p: ("shitpost", 0.94)
                    if ("传出去" in str(p.get("forward_chat_log") or "") or "尬吹" in str(p.get("forward_chat_log") or ""))
                    else ("normal_share", 0.95),
                )
                plugin._decision_client = dc2
                try:
                    t_s2 = time.monotonic()
                    res_collapsed = await plugin.process_group_message(
                        _make_group_msg(
                            message_id="fwd_nested_2",
                            sender_id="u2",
                            timestamp=t0 + 10060.0,
                            forward_nodes=collapsed_xml_outer,
                        )
                    )
                    self.assertLess(time.monotonic() - t_s2, 1.5)
                    assert res_collapsed is not None
                    self.assertTrue(res_collapsed["triggered"])
                    self.assertEqual(res_collapsed["match_kind"], "forward_shitpost")
                    self.assertIn("2018年旧榜单排名截图", str(captured[-1]["body"]["input"]))

                    # 3f. 纯图合并转发（入站 image.data 为空，仅 hash）：命中重复后零 VLM 开销补查宿主 Images 表已有描述
                    img_sp_hash = "e" * 64
                    ctx.image_rows[img_sp_hash] = {
                        "image_hash": img_sp_hash,
                        "vlm_processed": True,
                        "is_banned": False,
                        "description": "【截图】传出去，外群拿旧图造假引战聊天截图",
                    }
                    pure_img_fwd = [
                        {
                            "user_nickname": "外群图搬运",
                            "message_id": "pimg_1",
                            "content": [{"type": "image", "hash": img_sp_hash, "data": ""}],
                        }
                    ]
                    plugin._group_last_roast.clear()
                    captured.clear()
                    self.assertIsNone(
                        await plugin.process_group_message(
                            _make_group_msg(
                                message_id="fwd_pimg_1",
                                sender_id="u1",
                                timestamp=t0 + 20000.0,
                                forward_nodes=pure_img_fwd,
                            )
                        )
                    )
                    res_pimg = await plugin.process_group_message(
                        _make_group_msg(
                            message_id="fwd_pimg_2",
                            sender_id="u2",
                            timestamp=t0 + 20020.0,
                            forward_nodes=pure_img_fwd,
                        )
                    )
                    assert res_pimg is not None
                    self.assertTrue(res_pimg["triggered"])
                    self.assertEqual(res_pimg["match_kind"], "forward_shitpost")
                    self.assertIn("外群拿旧图造假引战聊天截图", str(captured[-1]["body"]["input"]))

                    # 3g. 首次合并转发撞上群里先前发过的【单图】（L0 内嵌图哈希）-> 即使仅隔 20 秒也过搬屎判定立刻出警
                    single_img_hash = "d" * 64
                    ctx.image_rows[single_img_hash] = {
                        "image_hash": single_img_hash,
                        "vlm_processed": True,
                        "is_banned": False,
                        "description": "【截图】2018年旧畅销榜截图",
                    }
                    plugin._group_last_roast.clear()
                    captured.clear()
                    await plugin.process_group_message(
                        _make_group_msg(
                            message_id="orig_single_chart",
                            sender_id="u1",
                            timestamp=t0 + 30000.0,
                            image_items=[{"hash": single_img_hash}],
                        ),
                        index_only=True,
                    )
                    first_fwd_hitting_img = [
                        {
                            "user_nickname": "外群人",
                            "message_id": "fi_1",
                            "content": [{"type": "image", "hash": single_img_hash, "data": ""}],
                        },
                        {
                            "user_nickname": "外群人",
                            "message_id": "fi_2",
                            "content": [{"type": "text", "data": "传出去 拿旧图也能登顶"}],
                        },
                    ]
                    t_s3 = time.monotonic()
                    res_fwd_img = await plugin.process_group_message(
                        _make_group_msg(
                            message_id="fwd_first_hit_img",
                            sender_id="u2",
                            timestamp=t0 + 30020.0,
                            forward_nodes=first_fwd_hitting_img,
                        )
                    )
                    self.assertLess(time.monotonic() - t_s3, 1.5)
                    assert res_fwd_img is not None
                    self.assertTrue(res_fwd_img["triggered"])
                    self.assertEqual(res_fwd_img["match_kind"], "forward_shitpost")
                    self.assertEqual(res_fwd_img["origin_message_id"], "orig_single_chart")

                    # 3h. 首次合并转发经 L1/L2 撞上群里先前发过的【纯文字事实】-> 判搬屎则跳过 min_age 与挂起立刻出警；
                    #     非搬屎的普通合并转发在 min_age 内撞上同事实则放行不误炸
                    ctx.embeddings["某游戏登顶公告"] = [0.0, 0.0, -1.0, 0.0]
                    ctx.embeddings["外群尬吹某游戏登顶"] = [0.0, 0.0, -1.0, 0.0]
                    ctx.embeddings["正经分析某游戏登顶"] = [0.0, 0.0, -1.0, 0.0]
                    plugin._group_last_roast.clear()
                    captured.clear()
                    await plugin.process_group_message(
                        _make_group_msg(
                            message_id="orig_plain_fact",
                            sender_id="u1",
                            timestamp=t0 + 40000.0,
                            text="官方发布某游戏登顶公告并公开新活动详情",
                        ),
                        index_only=True,
                    )
                    # 非搬屎普通转发仅隔 20 秒 -> 放行不出警
                    normal_fwd_text = [
                        {
                            "user_nickname": "分析佬",
                            "message_id": "fn_1",
                            "content": [{"type": "text", "data": "正经分析某游戏登顶背后的流水与活动结构"}],
                        }
                    ]
                    self.assertIsNone(
                        await plugin.process_group_message(
                            _make_group_msg(
                                message_id="fwd_norm_hit_txt",
                                sender_id="u3",
                                timestamp=t0 + 40020.0,
                                forward_nodes=normal_fwd_text,
                            )
                        )
                    )
                    # 搬屎首次转发仅隔 40 秒 -> 经 L1/L2 命中先前文字 + 搬屎判定确认 -> 跳过 30m 间隔与 5s 挂起立刻出警！
                    shitpost_fwd_text = [
                        {
                            "user_nickname": "乐子人",
                            "message_id": "fs_1",
                            "content": [{"type": "text", "data": "外群尬吹某游戏登顶宇宙第一，全网笑疯"}],
                        }
                    ]
                    t_s4 = time.monotonic()
                    res_fwd_txt = await plugin.process_group_message(
                        _make_group_msg(
                            message_id="fwd_sp_hit_txt",
                            sender_id="u4",
                            timestamp=t0 + 40040.0,
                            forward_nodes=shitpost_fwd_text,
                        )
                    )
                    self.assertLess(time.monotonic() - t_s4, 1.5)
                    assert res_fwd_txt is not None
                    self.assertTrue(res_fwd_txt["triggered"])
                    self.assertEqual(res_fwd_txt["match_kind"], "forward_shitpost")
                    self.assertEqual(res_fwd_txt["origin_message_id"], "orig_plain_fact")
                finally:
                    plugin._decision_client = orig_router
                    await dc2.close()
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_nine_audit_fixes_multi_hash_dhash_failclosed_redact_backfill_dedup_observe_quiet(self) -> None:
        """回归验证 9 项审查修复：多图 SHA-256 整组匹配、纯色图 dHash 过滤、强制精判 fail-closed、常规精判脱敏、积压>6与带配文图片补录、超4096回查库、观察模式隔离、频率异常静默。"""
        import json

        # 1. 纯黑 / 纯白低信息量图禁止生成 dHash（避免 0000000000000000 碰撞）
        def _solid_png(rgb: tuple[int, int, int]) -> bytes:
            buf = BytesIO()
            Image.new("RGB", (180, 120), rgb).save(buf, format="PNG")
            return buf.getvalue()

        black_bytes = _solid_png((0, 0, 0))
        white_bytes = _solid_png((255, 255, 255))
        self.assertEqual(compute_dhash_from_bytes(black_bytes), "")
        self.assertEqual(compute_dhash_from_bytes(white_bytes), "")

        async def _run() -> None:
            t0 = 1_700_000_000.0
            h_a, h_b, h_c = "a" * 64, "b" * 64, "c" * 64
            h_blk = hashlib.sha256(black_bytes).hexdigest()
            h_wht = hashlib.sha256(white_bytes).hexdigest()

            # 2. 多图 SHA-256 整组匹配 + 纯黑白图不碰撞 + 强制精判缺客户端 fail-closed + 观察模式隔离 + 频率异常静默
            ctx = _FakeNativeCtx(
                self._tmp,
                image_bytes={h_blk: black_bytes, h_wht: white_bytes},
            )
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.roast.planner_first = False
            cfg.detection.image_wait_seconds = 0.0
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=None)
            try:
                # 2a. 纯黑图入库，2 小时后发纯白图 -> 不触发 dHash 误报
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_blk", sender_id="u1", timestamp=t0, image_items=[{"hash": h_blk}]),
                    index_only=True,
                )
                res_wht = await plugin.process_group_message(
                    _make_group_msg(message_id="m_wht", sender_id="u2", timestamp=t0 + 7200, image_items=[{"hash": h_wht}])
                )
                self.assertIsNone(res_wht)

                # 2b. 上午发主视觉 A，下午发 A+B+C -> 不误触发 SHA-256；傍晚再发 A+B+C -> 整组命中
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_kv_a", sender_id="u1", timestamp=t0, image_items=[{"hash": h_a}]),
                    index_only=True,
                )
                res_abc_first = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_kv_abc1",
                        sender_id="u2",
                        timestamp=t0 + 7200,
                        image_items=[{"hash": h_a}, {"hash": h_b}, {"hash": h_c}],
                    )
                )
                self.assertIsNone(res_abc_first)
                res_abc_dup = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_kv_abc2",
                        sender_id="u3",
                        timestamp=t0 + 14400,
                        image_items=[{"hash": h_a}, {"hash": h_b}, {"hash": h_c}],
                    )
                )
                assert res_abc_dup is not None
                self.assertTrue(res_abc_dup["triggered"])
                self.assertEqual(res_abc_dup["match_kind"], "image_hash")

                # 2c. 强制精判 verify_deterministic_hits=True 且客户端为 None -> 严格 fail-closed 不出警
                plugin._group_last_roast.clear()
                plugin._event_last_roast.clear()
                cfg.decision.verify_deterministic_hits = True
                res_fc = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_kv_fc",
                        sender_id="u4",
                        timestamp=t0 + 21600,
                        image_items=[{"hash": h_a}],
                    )
                )
                self.assertIsNone(res_fc)
                cfg.decision.verify_deterministic_hits = False

                # 2d. 观察模式命中后切回正式模式 -> 不被观察模式的去重拦截
                url = "https://example.com/news/observe_test"
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_obs_orig", sender_id="u1", timestamp=t0, text=url),
                    index_only=True,
                )
                plugin._group_last_roast.clear()
                cfg.roast.observe_only = True
                r_obs = await plugin.process_group_message(
                    _make_group_msg(message_id="m_obs_1", sender_id="u2", timestamp=t0 + 7200, text=url)
                )
                assert r_obs is not None
                self.assertEqual(r_obs["reason"], "observe_only")
                cfg.roast.observe_only = False
                r_real = await plugin.process_group_message(
                    _make_group_msg(message_id="m_obs_2", sender_id="u3", timestamp=t0 + 7300, text=url)
                )
                assert r_real is not None
                self.assertTrue(r_real["triggered"])

                # 2e. 永久去重模拟超 4096 内存淘汰后回查 SQLite -> 仍生效拦截
                plugin._group_last_roast.clear()
                plugin._event_last_roast.clear()
                plugin._event_dedup_evicted = True
                r_evicted = await plugin.process_group_message(
                    _make_group_msg(message_id="m_obs_3", sender_id="u4", timestamp=t0 + 7400, text=url)
                )
                assert r_evicted is not None
                self.assertFalse(r_evicted["triggered"])
                self.assertEqual(r_evicted["reason"], "event_dedup")
                plugin._event_dedup_evicted = False

                # 2f. respect_zero_frequency=True 且频率接口异常 -> fail-closed 静默不发
                url2 = "https://example.com/news/freq_err"
                await plugin.process_group_message(
                    _make_group_msg(message_id="m_fe_orig", sender_id="u1", timestamp=t0, text=url2),
                    index_only=True,
                )
                plugin._group_last_roast.clear()
                cfg.scope.respect_zero_frequency = True
                orig_freq = ctx.frequency.get_adjust

                async def _boom(_cid: str) -> float:
                    raise TimeoutError("freq timeout")

                ctx.frequency.get_adjust = _boom
                try:
                    r_fq = await plugin.process_group_message(
                        _make_group_msg(message_id="m_fe_2", sender_id="u2", timestamp=t0 + 7200, text=url2)
                    )
                    assert r_fq is not None
                    self.assertFalse(r_fq["triggered"])
                    self.assertEqual(r_fq["reason"], "zero_frequency")
                finally:
                    ctx.frequency.get_adjust = orig_freq
                    cfg.scope.respect_zero_frequency = False
            finally:
                await plugin.on_unload()

            # 3. 常规 Decision 请求脱敏：真实昵称、邮箱、链接均不外泄，但保留作品名与时间信息
            case_dir = self._tmp / "redact_and_backfill"
            case_dir.mkdir(parents=True, exist_ok=True)
            captured: list[dict[str, Any]] = []
            ctx2 = _FakeNativeCtx(
                case_dir,
                embeddings={"星海动画": [1.0, 0.0, 0.0, 0.0]},
            )
            cfg2 = MarsDetectorConfig()
            cfg2.scope.mode = "all"
            cfg2.roast.planner_first = False
            cfg2.detection.image_wait_seconds = 0.0
            dc = _make_mock_decision_client(captured=captured)
            plugin2 = self._build_plugin(ctx2, cfg=cfg2, decision_client=dc)
            try:
                await plugin2.process_group_message(
                    _make_group_msg(
                        message_id="m_priv_1",
                        sender_id="u1",
                        sender_name="真实昵称张三",
                        timestamp=t0,
                        text="星海动画第二季定档2027年4月，联系 foo@bar.com 详情 https://secret.example.org/p1",
                    ),
                    index_only=True,
                )
                await plugin2.process_group_message(
                    _make_group_msg(
                        message_id="m_priv_2",
                        sender_id="u2",
                        sender_name="真实昵称李四",
                        timestamp=t0 + 7200,
                        text="星海动画第二季定档2027年4月开播了，邮箱 baz@qux.org",
                    )
                )
                self.assertEqual(len(captured), 1)
                raw_input = captured[0]["body"]["input"]
                self.assertNotIn("真实昵称张三", raw_input)
                self.assertNotIn("真实昵称李四", raw_input)
                self.assertNotIn("foo@bar.com", raw_input)
                self.assertNotIn("baz@qux.org", raw_input)
                self.assertNotIn("https://secret.example.org/p1", raw_input)
                self.assertIn("星海动画", raw_input)
                self.assertIn("2027年4月", raw_input)
                parsed_in = json.loads(raw_input)
                self.assertTrue(parsed_in["current"]["sender"].startswith("user_"))
                self.assertNotEqual(parsed_in["current"]["sender"], parsed_in["candidates"][0]["sender"])

                # 4. 懒补录：7 条积压图片分两批全部补完（第 1 批 6 条保留标记，第 2 批补完第 7 条并清标记）
                #    + 带长配文的图片（已有配文向量）同样会登记并补录图内链接与描述！
                now_ts = time.time()
                for idx in range(7):
                    ih = f"{idx + 1:064x}"
                    ctx2.image_rows[ih] = {
                        "image_hash": ih,
                        "vlm_processed": False,
                        "is_banned": False,
                        "description": "",
                    }
                    # 第 0 条带长配文（>12 字），会立刻生成配文向量，但图尚未识别完成
                    caption = "官方公开最新动画企划主视觉图详情说明" if idx == 0 else ""
                    await plugin2.process_group_message(
                        _make_group_msg(
                            session_id="s_bf",
                            message_id=f"m_bf_{idx}",
                            sender_id="u1",
                            timestamp=now_ts - 60 + idx,
                            text=caption,
                            image_items=[{"hash": ih}],
                        ),
                        index_only=True,
                    )
                self.assertIn("s_bf", plugin2._sessions_with_pending_images)
                # 宿主 VLM 全部落库，其中第 0 条图片内含 B 站 BV 链接
                for idx in range(7):
                    ih = f"{idx + 1:064x}"
                    ctx2.image_rows[ih]["vlm_processed"] = True
                    ctx2.image_rows[ih]["description"] = (
                        "【截图】新番PV公开 https://www.bilibili.com/video/BV1ab411c7mD"
                        if idx == 0
                        else f"【截图】第{idx}条动画官宣定档明年四月开播详情"
                    )
                batch1 = await plugin2.backfill_pending_images("s_bf", now_ts=now_ts)
                self.assertEqual(batch1, 6)
                self.assertIn("s_bf", plugin2._sessions_with_pending_images)
                batch2 = await plugin2.backfill_pending_images("s_bf", now_ts=now_ts)
                self.assertEqual(batch2, 1)
                self.assertNotIn("s_bf", plugin2._sessions_with_pending_images)
                # 验证带长配文的第 0 条已补录图内 BV 链接进 mars_url_index！
                url_hit = plugin2._ensure_store().find_by_urls(
                    "s_bf",
                    ["bili:BV1ab411c7mD"],
                    min_ts=0.0,
                    max_ts=now_ts + 100.0,
                )
                assert url_hit is not None
                self.assertEqual(url_hit[0].message_id, "m_bf_0")
            finally:
                await plugin2.on_unload()

        asyncio.run(_run())

    def test_webui_config_schema_fully_localized(self) -> None:
        """验证 MaiBot 1.5 WebUI 配置面板所有分组与字段均具备中文标题、内联说明与枚举下拉文案。"""
        schema = MarsDetectorPlugin.build_config_schema()
        sections = schema["sections"]
        self.assertEqual(sections["plugin"]["title"], "基础开关")
        self.assertEqual(sections["scope"]["title"], "生效范围")
        self.assertEqual(sections["detection"]["title"], "检测与召回")
        self.assertEqual(sections["decision"]["title"], "Decision 精判")
        self.assertEqual(sections["roast"]["title"], "人设吐槽与防扰民")

        for sec_name, sec in sections.items():
            for fname, fmeta in sec["fields"].items():
                self.assertEqual(fmeta.get("x-description-display"), "inline", f"{sec_name}.{fname}")
                self.assertNotEqual(fmeta.get("label"), fname, f"{sec_name}.{fname} 缺少中文标题")
                self.assertTrue(str(fmeta.get("label") or "").strip(), f"{sec_name}.{fname} 标题为空")

        self.assertTrue(sections["plugin"]["fields"]["config_version"]["hidden"])
        for sec_name, fname in (("scope", "mode"), ("decision", "provider")):
            meta = sections[sec_name]["fields"][fname]
            self.assertEqual(meta["ui_type"], "select")
            self.assertTrue(meta["choices"])
            self.assertTrue(meta["x-option-labels"])

    def test_hold_before_single_decision_and_forward_vector_probe_first(self) -> None:
        """验证：1）普通裸图先挂起再单次精判（含强制精判）；2）聊天记录合并转发命中向量直接先精判再判搬屎并跳过挂起。"""
        import json

        async def _run() -> None:
            t0 = 1_700_000_000.0
            h_img = "ab" * 32
            ctx = _FakeNativeCtx(
                self._tmp,
                image_rows={
                    h_img: {
                        "image_hash": h_img,
                        "vlm_processed": True,
                        "is_banned": False,
                        "description": "【截图】《魔法少女小圆》剧场版定档预告海报公开",
                    },
                },
                embeddings={
                    "剧场版定档": [1.0, 0.0, 0.0, 0.0],
                    "羊宫妃那": [0.0, 1.0, 0.0, 0.0],
                    "作画回汇总": [0.0, 0.0, 1.0, 0.0],
                },
            )
            captured: list[dict[str, Any]] = []

            def mars_router(payload: dict[str, Any]) -> tuple[str, float]:
                cur = payload.get("current") or {}
                followups = cur.get("followup_texts") or []
                if any("画风" in x for x in followups):
                    return ("same_topic_discussion", 0.93)
                return ("same_news_or_meme", 0.94)

            def shitpost_router(payload: dict[str, Any]) -> tuple[str, float]:
                text = str(payload.get("forward_chat_log") or "")
                if "传出去" in text or "尬吹" in text:
                    return ("shitpost", 0.95)
                return ("normal_share", 0.94)

            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.roast.planner_first = False
            cfg.roast.followup_hold_seconds = 0.25
            cfg.roast.group_cooldown_seconds = 10
            cfg.roast.event_dedup_seconds = 0
            cfg.detection.min_age_minutes = 30.0
            cfg.decision.verify_deterministic_hits = True
            dc = _make_mock_decision_client(
                captured=captured,
                mars_router=mars_router,
                shitpost_router=shitpost_router,
            )
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc, disable_hold=False)
            try:
                # 历史原消息：原图 h_img + 羊宫妃那新闻 + 作画回汇总
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="orig_h_img",
                        sender_id="u0",
                        timestamp=t0,
                        image_items=[{"hash": h_img}],
                    ),
                    index_only=True,
                )
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="orig_ygfn",
                        sender_id="u0",
                        timestamp=t0 + 100.0,
                        text="羊宫妃那实装公主连结卡池后日服流水榜单截图",
                    ),
                    index_only=True,
                )
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="orig_sakuga",
                        sender_id="u0",
                        timestamp=t0 + 200.0,
                        text="本季动画优秀作画回汇总与原画师表整理",
                    ),
                    index_only=True,
                )

                # 1) 开启 verify_deterministic_hits=True，裸图命中原图先挂起，期间用户追评“画风感觉还行” -> 仅调用 1 次 Decision 并撤警
                captured.clear()
                t1 = asyncio.create_task(
                    plugin.process_group_message(
                        _make_group_msg(
                            message_id="m_det_hold",
                            sender_id="u1",
                            timestamp=t0 + 7200.0,
                            image_items=[{"hash": h_img}],
                        )
                    )
                )
                await asyncio.sleep(0.03)
                # 挂起尚未结束前，不应提前触发 Decision
                self.assertEqual(len(captured), 0)
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_det_follow",
                        sender_id="u1",
                        timestamp=t0 + 7205.0,
                        text="这画风感觉还行",
                    )
                )
                res1 = await asyncio.wait_for(t1, 1.5)
                assert res1 is not None
                self.assertFalse(res1["triggered"])
                self.assertEqual(res1["reason"], "non_share_intent")
                self.assertEqual(len(captured), 1)
                self.assertEqual(json.loads(captured[0]["body"]["input"])["current"]["followup_texts"], ["这画风感觉还行"])

                # 2) 聊天记录合并转发命中向量（且挂起窗口很大=5s）：直接先精判一遍 + 判搬屎 -> 跳过 5s 挂起与 30m 最小间隔立刻出警
                captured.clear()
                cfg.roast.followup_hold_seconds = 5.0
                fwd_sp = [
                    {
                        "user_nickname": "外群人",
                        "message_id": "fn_1",
                        "content": [{"type": "text", "data": "传出去 羊宫妃那实装后尬吹登顶力压fgo"}],
                    },
                    {
                        "user_nickname": "外群人2",
                        "message_id": "fn_2",
                        "content": [{"type": "text", "data": "这也太逆天了笑死"}],
                    },
                ]
                t_start = time.monotonic()
                res2 = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_fwd_vec_sp",
                        sender_id="u2",
                        timestamp=t0 + 160.0,  # 距 orig_ygfn 仅 60 秒 (< 30 分钟)
                        forward_nodes=fwd_sp,
                    )
                )
                elapsed_wall = time.monotonic() - t_start
                assert res2 is not None
                self.assertTrue(res2["triggered"])
                self.assertEqual(res2["match_kind"], "forward_shitpost")
                self.assertLess(elapsed_wall, 1.5, "合并转发命中向量后应立刻先精判并判搬屎，跳过 5 秒挂起")
                # 单次 Decision 请求并判 mars + shitpost = 仅 1 次请求
                self.assertEqual(len(captured), 1)
                self.assertIn("mars", captured[0]["body"]["questions"])
                self.assertIn("shitpost", captured[0]["body"]["questions"])
                self.assertIn("forward_chat_log", json.loads(captured[0]["body"]["input"]))

                # 3) 正常聊天记录合并转发命中向量且满最小间隔：单次并判确认非搬屎 -> 挂起但无追话 -> 不重复请求
                captured.clear()
                plugin._group_last_roast.clear()
                cfg.roast.followup_hold_seconds = 0.2
                fwd_norm = [
                    {
                        "user_nickname": "整理君",
                        "message_id": "fn_n1",
                        "content": [{"type": "text", "data": "本季动画优秀作画回汇总与原画师表分享整理"}],
                    },
                    {
                        "user_nickname": "整理君",
                        "message_id": "fn_n2",
                        "content": [{"type": "text", "data": "按集数列出了主要担当原画师名单"}],
                    },
                ]
                res3 = await plugin.process_group_message(
                    _make_group_msg(
                        message_id="m_fwd_vec_norm",
                        sender_id="u3",
                        timestamp=t0 + 7500.0,
                        forward_nodes=fwd_norm,
                    )
                )
                assert res3 is not None
                self.assertTrue(res3["triggered"])
                self.assertEqual(res3["match_kind"], "vector_decision")
                # 单次并判 mars + shitpost = 仅 1 次请求，挂起沉默不追加第 2 次
                self.assertEqual(len(captured), 1)

                # 4) 后台队列满时，on_message_received 仍优先记录追话并唤醒撤警（不会因队列满漏撤警）
                import _slowpoke_test_pkg.plugin as plugin_mod

                captured.clear()
                plugin._group_last_roast.clear()
                cfg.roast.followup_hold_seconds = 0.25
                t_full = asyncio.create_task(
                    plugin.process_group_message(
                        _make_group_msg(
                            message_id="m_qfull_img",
                            sender_id="u_qfull",
                            timestamp=t0 + 7800.0,
                            image_items=[{"hash": h_img}],
                        )
                    )
                )
                await asyncio.sleep(0.03)
                orig_max_bg = plugin_mod._MAX_BG_TASKS
                plugin_mod._MAX_BG_TASKS = 0
                try:
                    await plugin.on_receive_after_process(
                        message=_make_group_msg(
                            message_id="m_qfull_ask",
                            sender_id="u_qfull",
                            timestamp=t0 + 7804.0,
                            text="人设是谁",
                        )
                    )
                finally:
                    plugin_mod._MAX_BG_TASKS = orig_max_bg
                res_qfull = await asyncio.wait_for(t_full, 1.5)
                assert res_qfull is not None
                self.assertFalse(res_qfull["triggered"])
                self.assertEqual(res_qfull["reason"], "non_share_intent")
                self.assertEqual(len(captured), 0)

                # 5) 独立 _decision_sem 将同时并发的 Decision 精判限制在 4 槽以内
                active_cnt = 0
                peak_cnt = 0
                orig_judge = dc.judge

                async def _slow_judge(*args: Any, **kwargs: Any) -> Any:
                    nonlocal active_cnt, peak_cnt
                    active_cnt += 1
                    peak_cnt = max(peak_cnt, active_cnt)
                    try:
                        await asyncio.sleep(0.03)
                        return await orig_judge(*args, **kwargs)
                    finally:
                        active_cnt -= 1

                dc.judge = _slow_judge  # type: ignore[method-assign]
                try:
                    orig_entry = plugin._ensure_store().find_by_image_hashes(
                        "s_group_1", [h_img], min_ts=0.0, max_ts=t0 + 100.0
                    )
                    assert orig_entry is not None
                    cand = plugin_mod._Candidate(
                        entry=orig_entry[0],
                        match_kind="image_hash",
                        score_desc="same",
                        deterministic=True,
                    )
                    await asyncio.gather(
                        *[
                            plugin._verify_with_decision(
                                current_sender=f"u{i}",
                                current_summary="剧场版定档预告海报公开",
                                msg_ts=t0 + 8000.0,
                                candidates=[cand],
                            )
                            for i in range(8)
                        ]
                    )
                    self.assertLessEqual(peak_cnt, 4)
                    self.assertEqual(peak_cnt, 4)
                finally:
                    dc.judge = orig_judge  # type: ignore[method-assign]
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

    def test_reply_message_never_triggers_mars_on_quoted_card_or_origin(self) -> None:
        """回归验证：引用原消息（小程序卡片/链接/文本/旧图）不触发火星或公开核查，且过滤外部插件回灌摘要，不影响同人引用追问撤警。"""

        async def _run() -> None:
            t0 = 1_700_000_000.0
            h_card_img = "21" * 32
            h_old_img = "32" * 32
            ctx = _FakeNativeCtx(
                self._tmp,
                image_rows={
                    h_card_img: {
                        "image_hash": h_card_img,
                        "vlm_processed": True,
                        "is_banned": False,
                        "description": "【截图】B站视频封面 Deft直播谈在军队被霸凌",
                    },
                    h_old_img: {
                        "image_hash": h_old_img,
                        "vlm_processed": True,
                        "is_banned": False,
                        "description": "【截图】某新番定档预告主视觉海报",
                    },
                },
                embeddings={
                    "Deft直播谈在军队被霸凌": [1.0, 0.0, 0.0, 0.0],
                    "飞行员在军队也要被霸凌": [0.99, 0.1, 0.0, 0.0],
                    "新番定档预告": [0.0, 1.0, 0.0, 0.0],
                },
            )
            captured: list[dict[str, Any]] = []
            cfg = MarsDetectorConfig()
            cfg.scope.mode = "all"
            cfg.roast.planner_first = False
            cfg.roast.followup_hold_seconds = 0.25
            cfg.roast.group_cooldown_seconds = 10
            cfg.roast.event_dedup_seconds = 0
            cfg.detection.min_age_minutes = 10.0
            dc = _make_mock_decision_client(captured=captured, choice="same_news_or_meme", prob=0.95)
            plugin = self._build_plugin(ctx, cfg=cfg, decision_client=dc, disable_hold=False)
            try:
                # 1. 原消息：群友发 B 站小程序卡片 + 外部解析插件追加的 [B站视频信息]
                orig_card_msg = _make_group_msg(
                    message_id="1472685683",
                    sender_id="u_card",
                    sender_name="傷跡と幻肢痛",
                    timestamp=t0,
                    text=(
                        "[小程序] 哔哩哔哩：Deft直播谈在军队被霸凌！链接: https://b23.tv/UHK5TfJ\n"
                        "[B站视频信息: 《Deft直播谈在军队被霸凌！》 | UP: BLG真的是冠军 | 时长: 0:34]"
                    ),
                    image_items=[{"hash": h_card_img}],
                )
                await plugin.process_group_message(orig_card_msg, index_only=True)

                # 另存一条普通旧图原消息 h_old_img
                await plugin.process_group_message(
                    _make_group_msg(
                        message_id="orig_old_img",
                        sender_id="u_orig_img",
                        sender_name="情报员",
                        timestamp=t0 + 60.0,
                        image_items=[{"hash": h_old_img}],
                    ),
                    index_only=True,
                )
                indexed_before = plugin._stats["indexed"]

                # 2. 复现 21:58:54 事故：另一人引用小程序卡片 1472685683，被外部插件回灌了 [B站视频信息] text 段
                reply_card_msg = {
                    "message_id": "1289209261",
                    "session_id": "s_group_1",
                    "group_id": "g_1",
                    "sender_id": "u_mars",
                    "sender_name": "冻鳗火星人",
                    "timestamp": t0 + 9000.0,
                    "raw_message": [
                        {
                            "type": "reply",
                            "data": "1472685683",
                            "target_message_content": "[小程序] 哔哩哔哩：Deft直播谈在军队被霸凌！链接: https://b23.tv/UHK5TfJ[image]",
                        },
                        {"type": "at", "data": {"target_user_id": "u_card"}},
                        {"type": "text", "data": " 飞行员在军队也要被霸凌"},
                        {
                            "type": "text",
                            "data": "\n[B站视频信息: 《Deft直播谈在军队被霸凌！》 | UP: BLG真的是冠军 | 时长: 0:34]",
                        },
                    ],
                    "processed_plain_text": (
                        "[回复了傷跡と幻肢痛的消息: [小程序] 哔哩哔哩：Deft直播谈在军队被霸凌！链接: https://b23.tv/UHK5TfJ] "
                        "飞行员在军队也要被霸凌\n[B站视频信息: 《Deft直播谈在军队被霸凌！》 | UP: BLG真的是冠军 | 时长: 0:34]"
                    ),
                }
                res_reply_card = await plugin.process_group_message(reply_card_msg)
                self.assertIsNone(res_reply_card)
                self.assertEqual(len(captured), 0, "纯文字引用卡片不应触发任何 Decision 调用")
                self.assertEqual(len(ctx.sent_hybrids), 0)
                self.assertEqual(plugin._stats["indexed"], indexed_before, "纯文字引用回复不应污染索引")

                # 3. 引用旧消息回复带后知后觉句式 -> 不触发公开核查
                reply_late_msg = {
                    "message_id": "m_reply_late",
                    "session_id": "s_group_1",
                    "group_id": "g_1",
                    "sender_id": "u_mars",
                    "sender_name": "冻鳗火星人",
                    "timestamp": t0 + 9100.0,
                    "raw_message": [
                        {"type": "reply", "data": "1472685683", "target_message_content": "某动画制作决定"},
                        {"type": "text", "data": "我才知道这部作品居然真的动画化了"},
                    ],
                    "processed_plain_text": "[回复了消息: 某动画制作决定] 我才知道这部作品居然真的动画化了",
                }
                self.assertIsNone(await plugin.process_group_message(reply_late_msg))
                self.assertEqual(len(captured), 0)

                # 4. 引用旧图消息 orig_old_img 本身并重发同一张图 -> 排除被引用原消息本身，不对 orig_old_img 出警
                reply_same_img = {
                    "message_id": "m_reply_same_img",
                    "session_id": "s_group_1",
                    "group_id": "g_1",
                    "sender_id": "u_mars",
                    "sender_name": "冻鳗火星人",
                    "timestamp": t0 + 9200.0,
                    "raw_message": [
                        {"type": "reply", "data": "orig_old_img", "target_message_content": "[图片]"},
                        {"type": "image", "hash": h_old_img, "data": ""},
                    ],
                    "processed_plain_text": "[回复了消息: [图片]] [图片]",
                }
                res_same = await plugin.process_group_message(reply_same_img)
                self.assertIsNone(res_same)
                self.assertEqual(len(ctx.sent_hybrids), 0)

                # 5. 发裸图挂起后，同发送者通过【引用该裸图】追问“人设是谁” -> 仍正常记录追话并立即撤警
                captured.clear()
                t_hold = asyncio.create_task(
                    plugin.process_group_message(
                        _make_group_msg(
                            message_id="m_bare_for_reply_q",
                            sender_id="u_asker",
                            sender_name="提问者",
                            timestamp=t0 + 9300.0,
                            image_items=[{"hash": h_old_img}],
                        )
                    )
                )
                await asyncio.sleep(0.03)
                reply_q = {
                    "message_id": "m_reply_q",
                    "session_id": "s_group_1",
                    "group_id": "g_1",
                    "sender_id": "u_asker",
                    "sender_name": "提问者",
                    "timestamp": t0 + 9305.0,
                    "raw_message": [
                        {"type": "reply", "data": "m_bare_for_reply_q", "target_message_content": "[图片]"},
                        {"type": "text", "data": "人设是谁"},
                    ],
                    "processed_plain_text": "[回复了消息: [图片]] 人设是谁",
                }
                self.assertIsNone(await plugin.process_group_message(reply_q))
                res_hold = await asyncio.wait_for(t_hold, 1.5)
                assert res_hold is not None
                self.assertFalse(res_hold["triggered"])
                self.assertEqual(res_hold["reason"], "non_share_intent")
                self.assertEqual(len(captured), 0)
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

if __name__ == "__main__":
    unittest.main()
