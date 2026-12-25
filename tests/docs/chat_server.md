# 会話・通信・性能

生成、保存、ストリーム、再接続、履歴、性能を変更するとき。この表から関係するテストだけを選びます。通常の実装前にテスト本体を通読する必要はありません。

| テストファイル | 主な対象 |
|---|---|
| [test_background_stream_parts.py](../test_background_stream_parts.py) | `background_stream_*` 部品の名前解決と読み込み順（`background_chat_task` からの抽出） |
| [test_chat_error_persist_regressions.py](../test_chat_error_persist_regressions.py) | chat / error / persist |
| [test_connection_status_regressions.py](../test_connection_status_regressions.py) | connection / status |
| [test_generation_restart_resilience.py](../test_generation_restart_resilience.py) | generation / restart / resilience |
| [test_history_document_text_regressions.py](../test_history_document_text_regressions.py) | history / document / text |
| [test_math_steps_server.py](../test_math_steps_server.py) | 数学ステップの設定・プロンプト・進捗API・簡略化API・メッセージ状態 |
| [test_message_task_check.py](../test_message_task_check.py) | メッセージ内タスクリストのチェック状態トグル |
| [test_network_read_deadline.py](../test_network_read_deadline.py) | network / read / deadline |
| [test_performance_regressions.py](../test_performance_regressions.py) | performance |
| [test_processing_time_regressions.py](../test_processing_time_regressions.py) | 回答処理時間の内訳・メッセージ応答 |
| [test_prompt_prefix_stability.py](../test_prompt_prefix_stability.py) | prompt / prefix / stability |
| [test_request_timing_regressions.py](../test_request_timing_regressions.py) | request / timing |
| [test_stream_late_subscriber_regressions.py](../test_stream_late_subscriber_regressions.py) | stream / late / subscriber |
| [test_stream_transport_regressions.py](../test_stream_transport_regressions.py) | stream / transport |
| [test_thread_content_search.py](../test_thread_content_search.py) | 履歴の本文検索（保存時暗号化の復号照合）・検索の直列化と待機／429・検索語をログに残さない |

実行・失敗時の手順は [workflow.md](workflow.md) を参照してください。
