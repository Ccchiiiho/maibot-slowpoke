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
    extract_normalized_urls,
    hamming_distance_hex,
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
    emoji_only: bool = False,
) -> dict[str, Any]:
    raw: list[dict[str, Any]] = []
    if text:
        raw.append({"type": "text", "data": text})
    for img in image_items or []:
        raw.append({"type": "image", **img})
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
) -> MarsDecisionClient:
    rest = (1.0 - prob) / 4.0
    probs = {
        "same_news_or_meme": rest,
        "same_event_new_update": rest,
        "same_topic_discussion": rest,
        "callback_or_quote": rest,
        "unrelated": rest,
    }
    probs[choice] = prob

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        if captured is not None:
            import json

            captured.append({"url": str(request.url), "headers": dict(request.headers), "body": json.loads(body)})
        if status_code != 200:
            return httpx.Response(status_code, json={"error": "rate_limited"})
        answers: dict[str, Any] = {
            "mars": {"type": "choice", "choice": choice, "probabilities": probs}
        }
        if '"best_candidate"' in body:
            answers["best_candidate"] = {
                "type": "choice",
                "choice": best_candidate,
                "probabilities": {best_candidate: 0.9},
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
    ) -> MarsDetectorPlugin:
        plugin = MarsDetectorPlugin()
        plugin._fallback_cfg = cfg or MarsDetectorConfig()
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

                # 两条原生图片消息直接走宿主 Images 表完成精确去重，无需任何跨插件补录协议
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
                self.assertEqual(plugin._stats["roasts_sent"], 1)
                hit = plugin._ensure_store().find_by_image_hashes("s_group_1", [second], min_ts=0, max_ts=2e9)
                self.assertIsNotNone(hit)
                self.assertEqual(hit[0].image_hashes, (first, second))
            finally:
                await plugin.on_unload()

        asyncio.run(_run())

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


if __name__ == "__main__":
    unittest.main()
