# 画像・音声・動画・ツール

メディア、生成ファイル、OCR、Python・MCPの実行を変更するとき。この表から関係するテストだけを選びます。通常の実装前にテスト本体を通読する必要はありません。

| テストファイル | 主な対象 |
|---|---|
| [test_agentic_image_regressions.py](../test_agentic_image_regressions.py) | agentic / image |
| [test_branch_image_tools.py](../test_branch_image_tools.py) | branch / image / tools |
| [test_audio_model_fixes.py](../test_audio_model_fixes.py) | audio / model / fixes |
| [test_canvas_mode.py](../test_canvas_mode.py) | canvas / mode |
| [test_coding_mode.py](../test_coding_mode.py) | coding / mode |
| [test_coding_mode_branches.py](../test_coding_mode_branches.py) | coding / mode / branches |
| [test_create_file_tool.py](../test_create_file_tool.py) | create / file / tool |
| [test_deepseek_python_tool.py](../test_deepseek_python_tool.py) | deepseek / python / tool |
| [test_edit_file_tool.py](../test_edit_file_tool.py) | edit / file / tool |
| [test_gemini_agentic_timeout_regressions.py](../test_gemini_agentic_timeout_regressions.py) | gemini / agentic / timeout |
| [test_gemini_file_upload_config_regressions.py](../test_gemini_file_upload_config_regressions.py) | gemini / file / upload / config |
| [test_gemini_file_parts_regressions.py](../test_gemini_file_parts_regressions.py) | gemini / file / parts / wiring |
| [test_gemini_grounding_citation_regressions.py](../test_gemini_grounding_citation_regressions.py) | gemini / grounding / citation |
| [test_gemini_local_python_docs_regressions.py](../test_gemini_local_python_docs_regressions.py) | gemini / local / python / docs |
| [test_gemini_manual_function_parts_regressions.py](../test_gemini_manual_function_parts_regressions.py) | gemini / manual / function / parts / display_name |
| [test_gemini_tool_combination_regressions.py](../test_gemini_tool_combination_regressions.py) | gemini / tool / combination |
| [test_gemini_transcribe_models.py](../test_gemini_transcribe_models.py) | gemini / transcribe / models |
| [test_gpt_image_26.py](../test_gpt_image_26.py) | gpt / image / 2.6 / complexity / gif |
| [test_grok_imagine_image_2.py](../test_grok_imagine_image_2.py) | grok / imagine / image / 2 |
| [test_grok_video_lite.py](../test_grok_video_lite.py) | grok / video / lite |
| [test_ideogram_models.py](../test_ideogram_models.py) | ideogram / models |
| [test_lyria_realtime_regressions.py](../test_lyria_realtime_regressions.py) | lyria / realtime |
| [test_mcp_execution.py](../test_mcp_execution.py) | mcp / execution |
| [test_mcp_frontend_parts.py](../test_mcp_frontend_parts.py) | mcp / frontend / parts |
| [test_mcp_models_registry.py](../test_mcp_models_registry.py) | mcp / models / registry |
| [test_mcp_release_allowlist.py](../test_mcp_release_allowlist.py) | mcp / release / allowlist |
| [test_mcp_tools_namespace.py](../test_mcp_tools_namespace.py) | mcp / tools / namespace |
| [test_mcp_url_security.py](../test_mcp_url_security.py) | mcp / url / security |
| [test_mistral_ocr.py](../test_mistral_ocr.py) | mistral / ocr |
| [test_nano_banana_2_lite.py](../test_nano_banana_2_lite.py) | nano / banana / 2 / lite |
| [test_nano_banana_3.py](../test_nano_banana_3.py) | nano / banana / 3 |
| [test_new_voice_model_options.py](../test_new_voice_model_options.py) | new / voice / model / options |
| [test_openai_code_interpreter_images.py](../test_openai_code_interpreter_images.py) | openai / code / interpreter / images |
| [test_openai_transcription_models.py](../test_openai_transcription_models.py) | openai / transcription / models |
| [test_realtime_provider_protocols.py](../test_realtime_provider_protocols.py) | realtime / provider / protocols |
| [test_realtime_live_turns_and_duplex.py](../test_realtime_live_turns_and_duplex.py) | realtime / live turns / full duplex |
| [test_realtime_sts_regressions.py](../test_realtime_sts_regressions.py) | realtime / sts |
| [test_voice_studio_regressions.py](../test_voice_studio_regressions.py) | voice / studio |
| [test_realtime_text_input_regressions.py](../test_realtime_text_input_regressions.py) | realtime / text input |
| [test_xai_live_stt.py](../test_xai_live_stt.py) | xai / live / stt |
| [test_xai_stt_models.py](../test_xai_stt_models.py) | xai / stt / models |
| [test_anime_denoise_regressions.py](../test_anime_denoise_regressions.py) | anime denoise / WebGPU / ONNX model route / licenses |
| [test_waifu2x_regressions.py](../test_waifu2x_regressions.py) | waifu2x / WebGPU / WASM / SHA-256 parity / background & local sync |
| [test_realesrgan_regressions.py](../test_realesrgan_regressions.py) | realesrgan / WebGPU / WASM / SHA-256 parity / streaming resampler & PNG / local sync |

実行・失敗時の手順は [workflow.md](workflow.md) を参照してください。
