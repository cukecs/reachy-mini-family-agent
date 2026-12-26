from __future__ import annotations

import json
import unittest

from reachy_ai.network_tools import (
    NetworkToolResult,
    _weather_location_candidates,
    ground_network_reply,
    select_network_tool,
)


class NetworkToolSelectionTests(unittest.TestCase):
    def test_explicit_search_uses_search_tool(self) -> None:
        selected = select_network_tool("帮我上网查一下 Reachy Mini 的最新消息")
        self.assertIsNotNone(selected)
        self.assertEqual(selected[0], "search")
        self.assertEqual(selected[1]["query"], "Reachy Mini 的最新消息")

    def test_weather_extracts_location(self) -> None:
        selected = select_network_tool("北京今天会不会下雨？")
        self.assertEqual(selected, ("weather", {"location": "北京"}))

    def test_weather_geocoding_retries_without_province(self) -> None:
        self.assertEqual(_weather_location_candidates("湖南株洲"), ["湖南株洲", "株洲"])

    def test_time_maps_known_city_to_timezone(self) -> None:
        selected = select_network_tool("东京现在几点？")
        self.assertEqual(selected[0], "time")
        self.assertEqual(selected[1]["timezone"], "Asia/Tokyo")

    def test_ordinary_chat_does_not_access_network(self) -> None:
        self.assertIsNone(select_network_tool("给我讲一个简短的笑话"))

    def test_weather_tool_directly_answers_without_an_llm(self) -> None:
        result = NetworkToolResult(
            "weather",
            json.dumps(
                {
                    "resolved_location": {"admin1": "湖南", "name": "株洲"},
                    "current": {
                        "condition": "晴",
                        "temperature_c": 25.0,
                        "apparent_temperature_c": 28.0,
                        "relative_humidity_percent": 82,
                        "wind_speed_kmh": 11.8,
                    },
                    "daily_forecast": [],
                },
                ensure_ascii=False,
            ),
            {"location": "株洲"},
        )
        reply = ground_network_reply("株洲天气怎么样", result, "")
        self.assertIn("联网查到", reply)
        self.assertIn("湖南株洲", reply)
        self.assertIn("25.0℃", reply)

    def test_meta_and_negated_search_complaints_do_not_trigger_web_search(self) -> None:
        self.assertIsNone(
            select_network_tool("嗯，我不是讲的这个技术，我是说你记住你以后搜索到的内容，你自己把它精华一下。")
        )
        self.assertIsNone(
            select_network_tool("我是说你以后搜索到的内容，你记得自己精华一下。")
        )
        self.assertIsNone(
            select_network_tool("我又没有要你搜索内容，我是说要你自己提炼精华，你怎么反复的跟我搜索？")
        )
        self.assertIsNone(
            select_network_tool("我刚才也没要你搜索，你为什么自己还要去搜索内容啊？")
        )
        selected = select_network_tool("查一下中国东航的当前股价。")
        self.assertIsNotNone(selected)
        self.assertEqual(selected[0], "search")

    def test_search_results_are_distilled_by_llm_not_dumped_raw(self) -> None:
        from unittest.mock import patch
        from reachy_ai.robot_agent import RobotBrain, _clean_for_speech, _strip_raw_tool_markup

        brain = RobotBrain()
        fake_result = NetworkToolResult(
            "search",
            json.dumps(
                {
                    "provider": "DDGS",
                    "query": "中国东航的当前股价",
                    "results": [
                        {
                            "title": "中国东航 3.31 (0.91%)_新浪财经",
                            "snippet": "当前股价 3.31 元",
                            "url": "https://finance.sina.com.cn/example",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            {"query": "中国东航的当前股价", "max_results": 5},
        )
        captured_messages: list[list[dict]] = []

        def fake_chat(messages, *, route=None, max_tokens=260, temperature=0.65):
            captured_messages.append(messages)
            return "中国东航当前股价约3.31元。", {"route": "local", "model_id": "deepseek"}

        brain._route = lambda _text: {"route": "local", "confidence": 0.96}
        brain._chat = fake_chat
        with patch("reachy_ai.robot_agent.maybe_use_network_tool", return_value=fake_result):
            reply, _ = brain.answer("查一下中国东航的当前股价。")
        self.assertEqual(reply, "中国东航当前股价约3.31元。")
        self.assertTrue(captured_messages)
        self.assertIn("提炼精华", captured_messages[0][0]["content"])

        leaked = (
            '<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="dev_search_code">\n'
            '<｜｜DSML｜｜ parameter name="query" string="true">maybe_use_network_tool</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>'
        )
        self.assertEqual(_strip_raw_tool_markup(leaked), "")
        self.assertEqual(_clean_for_speech("好的。" + leaked), "好的。")


if __name__ == "__main__":
    unittest.main()
