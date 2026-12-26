        const MODELS = [
            {
                category: "Gemini 4 / 3.8 / 3.7 / 3.6 / 3.5",
                icon: "fas fa-star text-yellow-400",
                description: "Google's latest multimodal models",
                items: [
                    { id: "gemini-4-neon", implementedAt: "2026-12-12", implementedRank: 12371, quickEmoji: "🌃", name: "Gemini 4 Neon", desc: "Frontier-level Gemini 4 model for complex coding, analytical reasoning, and high-frequency enterprise workflows, with a 1M-token context window, long decodes, and thinking levels up to xhigh.", price: "In $3.00/1M, Out $15.00/1M", agenticView: true },
                    { id: "gemini-4-helium", implementedAt: "2026-12-19", implementedRank: 12441, quickEmoji: "🎈", name: "Gemini 4 Helium", desc: "High-efficiency Gemini 4 model succeeding Gemini 4 Hydrogen for high-volume coding, document analysis, and parallel subagent workflows, with a 1M-token context window, 64K default output, and thinking levels from minimal to xhigh.", price: "In $1.50/1M, Out $7.50/1M", agenticView: true },
                    { id: "gemini-4-hydrogen", implementedAt: "2026-11-13", implementedRank: 11652, quickEmoji: "💧", name: "Gemini 4 Hydrogen", desc: "Fast, efficient Gemini 4 model for everyday coding, agentic workflows, and multimodal knowledge work, with a 1M-token context window, long decodes, and thinking levels up to xhigh.", price: "In $1.50/1M, Out $7.50/1M", agenticView: true },
                    { id: "gemini-4-carbon", implementedAt: "2026-11-13", implementedRank: 11651, quickEmoji: "💠", name: "Gemini 4 Carbon", desc: "Strongest reasoning model for complex software engineering, multimodal knowledge work, scientific reasoning, and cybersecurity defense, with a 1M-token context window and long decodes.", price: "In $2.00/1M, Out $10.00/1M (through 2026-11-30)", agenticView: true },
                    { id: "gemini-4-argon", implementedAt: "2026-10-16", implementedRank: 10921, quickEmoji: "⚛️", name: "Gemini 4 Argon", desc: "Flagship reasoning model for complex coding, agentic workflows, and multimodal tasks, with a 1M-token context window and long decodes.", price: "In $2.00/1M, Out $10.00/1M (through 2026-11-30)", agenticView: true },
                    { id: "gemini-3.8-flash", implementedAt: "2026-09-05", implementedRank: 9160, quickEmoji: "⚡", name: "Gemini 3.8 Flash", desc: "Most intelligent Flash model for long-horizon software engineering, autonomous agents, and complex enterprise workflows.", price: "In $0.75/1M, Out $3.75/1M (through 2026-12-31)", agenticView: true },
                    { id: "gemini-3.8-flash-cyber", implementedAt: "2026-09-20", implementedRank: 9180, quickEmoji: "🛡️", name: "Gemini 3.8 Flash Cyber", desc: "Gemini 3.8 Flash post-trained for cybersecurity workflows. Vertex AI only; access is allowlisted by Google.", price: "Google Cloud Standard PayGo / Flex PayGo / Priority PayGo", agenticView: true },
                    { id: "gemini-3.7-flash", implementedAt: "2026-08-14", implementedRank: 8000, quickEmoji: "⚡", name: "Gemini 3.7 Flash", desc: "Most capable Flash model for complex coding, agentic workflows, and multimodal tasks.", price: "In $0.75/1M, Out $3.75/1M (introductory)", agenticView: true },
                    { id: "gemini-3.6-flash", implementedAt: "2026-07-30", implementedRank: 6411, quickEmoji: "⚡", name: "Gemini 3.6 Flash", desc: "Latest Flash model for agentic, coding, and multimodal tasks.", price: "In $0.75/1M, Out $3.75/1M (through 2026-12-31)", agenticView: true },
                    { id: "gemini-3.5-flash", implementedAt: "2026-06-13", implementedRank: 5900, quickEmoji: "✨", name: "Gemini 3.5 Flash", desc: "Most intelligent Gemini 3.5 model built for speed.", price: "In $1.50/1M, Out $9.00/1M", agenticView: true },
                    { id: "gemini-3.5-flash-lite", implementedAt: "2026-07-30", implementedRank: 6410, quickEmoji: "🚀", name: "Gemini 3.5 Flash-Lite", desc: "Fastest, lowest-cost Gemini 3.5 model for high-throughput execution.", price: "In $0.30/1M, Out $2.50/1M", agenticView: true },
                ]
            },
            {
                category: "Gemini 3.1 / Previous",
                icon: "fas fa-star text-yellow-400",
                description: "Previous Gemini 3.x generation models",
                items: [
                    { id: "gemini-3.1-flash-lite", implementedAt: "2026-07-30", implementedRank: 6440, quickEmoji: "💨", name: "Gemini 3.1 Flash-Lite", desc: "Stable, cost-efficient model for high-volume lightweight tasks.", price: "In $0.25/1M, Out $1.50/1M", agenticView: true },
                    { id: "gemini-3.1-pro-preview", implementedAt: "2026-02-20", implementedRank: 2430, name: "Gemini 3.1 Pro", desc: "Next-gen native multimodal model.", price: "In $2.00/1M, Out $12.00/1M (≤200k)" },
                    { id: "gemini-3.1-flash-lite-preview", implementedAt: "2026-03-04", implementedRank: 3000, name: "Gemini 3.1 Flash-Lite Preview", desc: "Retired preview model retained for chat history compatibility.", price: "In $0.25/1M, Out $1.50/1M", deprecated: true },
                    { id: "gemini-3-flash-preview", implementedAt: "2026-06-13", implementedRank: 5930, name: "Gemini 3.0 Flash", desc: "Fastest and most cost-efficient.", price: "In $0.50/1M, Out $3.00/1M" },
                    { id: "gemini-3-pro-preview", implementedAt: "2026-01-15", implementedRank: 100, name: "Gemini 3.0 Pro", desc: "Shut down by Google (March 2026). Retained for chat history compatibility.", price: "In $2.00/1M, Out $12.00/1M (≤200k)", deprecated: true }
                ]
            },
            {
                category: "Gemini 2.5",
                icon: "fas fa-history text-gray-400",
                description: "Gemini 2.5 generation models",
                items: [
                    { id: "gemini-2.5-pro", implementedAt: "2026-08-25", implementedRank: 8524, quickEmoji: "🧠", name: "Gemini 2.5 Pro", desc: "Most advanced Gemini 2.5 model for complex reasoning, coding, and long-context analysis.", price: "In $1.25/1M (≤200k), Out $10.00/1M (≤200k)" },
                    { id: "gemini-2.5-flash-lite", implementedAt: "2026-02-07", implementedRank: 1530, name: "Gemini 2.5 Flash-Lite", desc: "Fastest and most cost-efficient Gemini 2.5 model.", price: "In $0.10/1M, Out $0.40/1M" },
                    { id: "gemini-2.5-flash", implementedAt: "2026-02-07", implementedRank: 1531, name: "Gemini 2.5 Flash", desc: "Balanced performance.", price: "In $0.30/1M, Out $2.50/1M" }
                ]
            },
            {
                category: "Gemini Image (Banana)",
                icon: "fas fa-image text-pink-400",
                description: "Gemini image generation models",
                items: [
                    { id: "gemini-nano-banana-3", implementedAt: "2026-12-10", implementedRank: 12010, quickEmoji: "🍌", name: "Nano Banana 3", desc: "Image generation & editing with 1K/2K/4K/8K and custom WxH output, native alpha transparency, task presets for object cutout, layer decomposition, instance segmentation, depth and normal maps, direct upsampling, layered SVG, hard mask editing, video/PDF input, and Image Search grounding.", price: "In $1.50/1M; Text/Thinking Out $7.50/1M; Image Out $30/1M ($0.0336/1K, $0.0504/2K, $0.113/4K, $0.3402/8K)" },
                    { id: "gemini-2.5-flash-image", implementedAt: "2026-01-20", implementedRank: 120, quickEmoji: "🍌", name: "Nano Banana", desc: "Fast image generation.", price: "In $0.30/1M, Out $0.039/image" },
                    { id: "gemini-nano-banana-2.1", implementedAt: "2026-10-06", implementedRank: 9810, quickEmoji: "🍌", name: "Nano Banana 2.1", desc: "High-efficiency image generation and editing with 1K/2K/4K output, video input, and up to 14 reference images.", price: "In $1.50/1M; Text/Thinking Out $7.50/1M; Image Out $30/1M ($0.0336/1K, $0.0504/2K, $0.113/4K image)" },
                    { id: "gemini-3.1-flash-image", implementedAt: "2026-08-25", implementedRank: 8526, quickEmoji: "🍌", name: "Nano Banana 2", desc: "High-efficiency image generation and editing (stable).", price: "In $0.50/1M; Text/Thinking Out $3.00/1M; Image Out $60.00/1M ($0.067/1K image)" },
                    { id: "gemini-3.1-flash-image-preview", implementedAt: "2026-02-26", implementedRank: 2860, name: "Nano Banana 2 (Preview)", desc: "Retired preview retained for chat history compatibility. Use gemini-3.1-flash-image.", price: "In $0.50/1M, Out $0.067/1K image ($60/1M img tokens)", deprecated: true },
                    { id: "gemini-3.1-flash-lite-image", implementedAt: "2026-07-01", implementedRank: 6020, quickEmoji: "🍌", name: "Nano Banana 2 Lite", desc: "Low-latency Gemini image generation and editing with 1K output.", price: "In $0.25/1M; Text/Thinking Out $1.50/1M; Image Out $30/1M ($0.0336/1K image)" },
                    { id: "gemini-3-pro-image", implementedAt: "2026-08-25", implementedRank: 8525, quickEmoji: "🍌", name: "Nano Banana Pro", desc: "Professional image generation and editing with 4K output (stable).", price: "In $2.00/1M; Text/Thinking Out $12.00/1M; Image Out $120.00/1M ($0.134/1K-2K, $0.24/4K)" },
                    { id: "gemini-3-pro-image-preview", implementedAt: "2026-01-25", implementedRank: 130, name: "Nano Banana Pro (Preview)", desc: "Retired preview retained for chat history compatibility. Use gemini-3-pro-image.", price: "In $2.00/1M, Out $0.134 (1K/2K) or $0.24 (4K)", deprecated: true }
                ]
            },
            {
                category: "Gemini Video Generation",
                icon: "fas fa-clapperboard text-cyan-400",
                description: "Gemini video generation models (Veo 3.1 / Omni Flash)",
                items: [
                    { id: "gemini-omni-1.1-flash", implementedAt: "2026-09-02", implementedRank: 9010, quickEmoji: "🎬", name: "Gemini Omni 1.1 Flash", desc: "Fastest multimodal video generation and conversational editing from text, images, video, and audio (native audio in output).", price: "In $1.50/1M (text/image/video/audio); Text Out $9.00/1M; Video $17.50/1M (≈$0.10/sec)" },
                    { id: "gemini-omni-flash", implementedAt: "2026-08-25", implementedRank: 8522, quickEmoji: "🎬", name: "Gemini Omni Flash", desc: "Fast conversational video generation and editing from text and images.", price: "In $1.50/1M; Text Out $9.00/1M; Video ≈$0.10/sec" },
                    { id: "veo-3.1-generate-preview", implementedAt: "2026-08-25", implementedRank: 8521, quickEmoji: "🎥", name: "Veo 3.1", desc: "Cinematic video generation with native audio and 4K output.", price: "$0.40/sec (720p/1080p), $0.60/sec (4K)" },
                    { id: "veo-3.1-fast-generate-preview", implementedAt: "2026-08-25", implementedRank: 8520, name: "Veo 3.1 Fast", desc: "Low-cost, fast video generation from the Veo 3.1 family.", price: "$0.10/sec (720p), $0.12/sec (1080p)" },
                    { id: "veo-3.1-lite-generate-preview", implementedAt: "2026-08-25", implementedRank: 8519, name: "Veo 3.1 Lite", desc: "High-efficiency, developer-first video generation (no 4K).", price: "$0.05/sec (720p), $0.08/sec (1080p)" }
                ]
            },
            {
                category: "Gemini Music Generation",
                icon: "fas fa-music text-fuchsia-400",
                description: "Lyria music generation models",
                items: [
                    { id: "lyria-3.5", implementedAt: "2026-09-05", implementedRank: 9050, quickEmoji: "🎼", name: "Lyria 3.5", desc: "Full-length song generation from text or images with vocals, lyrics, and structured arrangements.", price: "See Google AI pricing" },
                    { id: "lyria-3-pro-preview", implementedAt: "2026-08-25", implementedRank: 8518, quickEmoji: "🎵", name: "Lyria 3 Pro", desc: "Flagship music generation for full-length songs with structural coherence.", price: "$0.08 / song" },
                    { id: "lyria-3-clip-preview", implementedAt: "2026-08-25", implementedRank: 8517, quickEmoji: "🎶", name: "Lyria 3 Clip", desc: "Short musical clips, loops, and previews (30 seconds).", price: "$0.04 / song" },
                    { id: "lyria-realtime-exp", implementedAt: "2026-08-25", implementedRank: 8516, name: "Lyria RealTime", desc: "Experimental realtime music generation with deep melodic control.", price: "Experimental (no vocals)" }
                ]
            },
            {
                category: "Gemini Transcription",
                icon: "fas fa-microphone text-teal-400",
                description: "Gemini speech-to-text transcription models",
                items: [
                    { id: "gemini-3.5-transcribe", implementedAt: "2026-08-27", implementedRank: 8621, quickEmoji: "🎙️", name: "Gemini 3.5 Transcribe", desc: "Audio-file speech-to-text with language detection, speaker diarization, word timestamps, and smart formatting (audio file up to 1 hour).", price: "In $2.00/1M (audio), Out $12.00/1M (text)" },
                    { id: "gemini-3.5-transcribe-live", implementedAt: "2026-08-27", implementedRank: 8622, quickEmoji: "🔴", name: "Gemini 3.5 Transcribe Live", desc: "Real-time low-latency streaming speech-to-text over the Live API (microphone input, sessions up to 10 minutes).", price: "In $3.50/1M (audio), Out $21.00/1M (text)" }
                ]
            },
            {
                category: "OpenAI Image Gen",
                icon: "fas fa-paint-brush text-purple-400",
                description: "GPT Image models",
                items: [
                    { id: "gpt-image-2.6-sunburst", implementedAt: "2026-11-07", implementedRank: 11550, quickEmoji: "🌅", name: "GPT-Image-2.6 Sunburst", desc: "Detailed visual work with complexity control and animated GIF output.", price: "Text In $5/1M; Image In $8/1M; Image Out $30/1M" },
                    { id: "gpt-image-2.6-flare", implementedAt: "2026-11-07", implementedRank: 11551, quickEmoji: "⚡", name: "GPT-Image-2.6 Flare", desc: "Fast iteration with complexity control and animated GIF output.", price: "Text In $5/1M; Image In $8/1M; Image Out $30/1M" },
                    { id: "gpt-image-2.5-sunburst", implementedAt: "2026-09-09", implementedRank: 9320, quickEmoji: "🌞", name: "GPT-Image-2.5 Sunburst", desc: "Most capable image generation and editing with precision-focused quality.", price: "Text In $5/1M; Image In $8/1M; Image Out $30/1M" },
                    { id: "gpt-image-2.5-flare", implementedAt: "2026-09-09", implementedRank: 9321, quickEmoji: "🔥", name: "GPT-Image-2.5 Flare", desc: "Fast, high-quality everyday image generation and editing.", price: "Text In $5/1M; Image In $8/1M; Image Out $30/1M" },
                    { id: "gpt-image-2", implementedAt: "2026-04-30", implementedRank: 4680, name: "GPT Image 2", desc: "State-of-the-art image generation and editing.", price: "Text In $5/1M; Image In $8/1M; Image Out $30/1M" },
                    { id: "gpt-image-1.5", implementedAt: "2026-03-13", implementedRank: 3410, name: "GPT Image 1.5", desc: "Previous-generation flagship image model.", price: "Text In $5/1M, Text Out $10/1M; Image Out $32/1M" },
                    { id: "gpt-image-1", implementedAt: "2026-03-13", implementedRank: 3411, name: "GPT Image 1", desc: "Standard quality.", price: "Text In $5/1M; Image Out $40/1M" },
                    { id: "gpt-image-1-mini", implementedAt: "2026-03-13", implementedRank: 3412, name: "GPT Image 1 Mini", desc: "Faster, lower resolution.", price: "Text In $2/1M; Image In $2.50/1M; Image Out $8/1M" }
                ]
            },
            {
                category: "OpenAI GPT",
                icon: "fas fa-brain text-green-400",
                description: "OpenAI's flagship models",
                items: [
                    { id: "gpt-6.3-astra", implementedAt: "2026-12-21", implementedRank: 12661, quickEmoji: "🌠", name: "GPT-6.3 Astra", desc: "Flagship reasoning model for complex coding, visual design, and research with 1.05M context. Native audio, video_read, and persistent reasoning are not yet wired in this client.", price: "In $8.00/1M, Cached $0.40/1M, Out $40.00/1M (over 272K: In $16.00, Out $60.00)" },
                    { id: "gpt-6-astra", implementedAt: "2026-10-02", implementedRank: 10443, quickEmoji: "🌟", name: "GPT-6 Astra", desc: "Most capable model for demanding reasoning, coding, and professional work with 1.05M context.", price: "In $10.00/1M, Cached $1.00/1M, Out $50.00/1M (over 272K: In $20.00, Out $75.00)" },
                    { id: "gpt-6.1-sol", implementedAt: "2026-10-02", implementedRank: 10442, quickEmoji: "🔆", name: "GPT-6.1 Sol", desc: "Near-Astra performance for complex work at a lower cost, with 1.05M context.", price: "In $2.00/1M, Cached $0.10/1M, Out $10.00/1M (over 272K: In $4.00, Out $15.00)" },
                    { id: "gpt-6.1-terra", implementedAt: "2026-10-27", implementedRank: 10444, quickEmoji: "🌍", name: "GPT-6.1 Terra", desc: "Fast, efficient visual reasoning, precise computer use, and clear, natural writing with 1.05M context.", price: "In $1.00/1M, Cached $0.05/1M, Out $5.00/1M (over 272K: In $2.00, Out $7.50)" },
                    { id: "gpt-6-luna", implementedAt: "2026-10-02", implementedRank: 10441, quickEmoji: "🌕", name: "GPT-6 Luna", desc: "Most efficient GPT-6 model for focused, high-volume tasks with 1.05M context.", price: "In $0.10/1M, Cached $0.01/1M, Out $0.50/1M (over 272K: In $0.20, Out $0.75)" },
                    { id: "gpt-6-sol", implementedAt: "2026-10-02", implementedRank: 10440, quickEmoji: "☀️", name: "GPT-6 Sol", desc: "GPT-6 model for complex coding and agentic workflows with 1.05M context.", price: "In $2.00/1M, Cached $0.20/1M, Out $10.00/1M (over 272K: In $4.00, Out $15.00)" },
                    { id: "gpt-5.6-sol", implementedAt: "2026-07-31", implementedRank: 6550, quickEmoji: "☀️", name: "GPT-5.6 Sol", desc: "Frontier reasoning model for complex professional work with 1.05M context.", price: "In $4.00/1M, Cached $0.40/1M, Out $20.00/1M (through 2026-11-30; over 272K: In $8.00, Out $30.00)" },
                    { id: "gpt-5.6-terra", implementedAt: "2026-07-31", implementedRank: 6560, quickEmoji: "🌍", name: "GPT-5.6 Terra", desc: "Balanced intelligence and cost for everyday work with 1.05M context.", price: "In $2.00/1M, Cached $0.20/1M, Out $12.00/1M (over 272K: In $4.00, Out $18.00)" },
                    { id: "gpt-5.6-luna", implementedAt: "2026-07-31", implementedRank: 6561, quickEmoji: "🌙", name: "GPT-5.6 Luna", desc: "Cost-efficient model for high-volume workloads with 1.05M context.", price: "In $0.20/1M, Cached $0.02/1M, Out $1.20/1M (over 272K: In $0.40, Out $1.80)" },
                    { id: "gpt-4o", implementedAt: "2026-06-04", implementedRank: 5820, name: "GPT-4o", desc: "Multimodal flagship model.", price: "In $2.50/1M, Out $10.00/1M" },
                    { id: "gpt-4o-mini", implementedAt: "2026-06-04", implementedRank: 5821, name: "GPT-4o mini", desc: "Fast, low-cost model.", price: "In $0.15/1M, Out $0.60/1M" },
                    { id: "gpt-5.5", implementedAt: "2026-04-26", implementedRank: 4500, name: "GPT-5.5", desc: "Experimental OpenAI model ID for accounts with access.", price: "In $5.00/1M, Out $30.00/1M" },
                    { id: "gpt-5.5-mini", implementedAt: "2026-04-26", implementedRank: 4501, name: "GPT-5.5 mini", desc: "Smaller and more cost-efficient GPT-5.5 tier.", price: "Pricing not publicly listed" },
                    { id: "gpt-5.5-nano", implementedAt: "2026-04-26", implementedRank: 4502, name: "GPT-5.5 nano", desc: "Smallest and fastest GPT-5.5 tier.", price: "Pricing not publicly listed" },
                    { id: "gpt-5.5-pro", implementedAt: "2026-04-26", implementedRank: 4503, name: "GPT-5.5 Pro", desc: "Higher-capacity GPT-5.5 tier for accounts with access.", price: "In $30.00/1M, Out $180.00/1M" },
                    { id: "gpt-5.4", implementedAt: "2026-03-08", implementedRank: 3150, name: "GPT-5.4", desc: "Experimental OpenAI model ID for accounts with access.", price: "In $2.50/1M, Out $15.00/1M" },
                    { id: "gpt-5.4-mini", implementedAt: "2026-03-08", implementedRank: 3151, name: "GPT-5.4 mini", desc: "Smaller and more cost-efficient GPT-5.4 tier.", price: "In $0.75/1M, Out $4.50/1M" },
                    { id: "gpt-5.4-nano", implementedAt: "2026-03-08", implementedRank: 3152, name: "GPT-5.4 nano", desc: "Smallest and fastest GPT-5.4 tier.", price: "In $0.20/1M, Out $1.25/1M" },
                    { id: "gpt-5.4-pro", implementedAt: "2026-03-08", implementedRank: 3153, name: "GPT-5.4 Pro", desc: "Higher-capacity GPT-5.4 tier for accounts with access.", price: "In $30.00/1M, Out $180.00/1M" },
                    { id: "gpt-5.2", implementedAt: "2026-02-15", implementedRank: 200, name: "GPT-5.2 (Responses API)", desc: "Most capable reasoning model.", price: "In $1.75/1M, Out $14.00/1M" },
                    { id: "gpt-5-search-api", implementedAt: "2026-02-02", implementedRank: 740, name: "GPT-5 Search (API)", desc: "Search-optimized model (Chat Completions).", price: "Model rates + Web search $10/1k calls" },
                    { id: "gpt-5.1", implementedAt: "2026-02-05", implementedRank: 200, name: "GPT-5.1", desc: "High intelligence.", price: "In $1.25/1M, Out $10.00/1M" },
                    { id: "gpt-5-mini", implementedAt: "2026-02-02", implementedRank: 770, name: "GPT-5 mini", desc: "Small and efficient.", price: "In $0.25/1M, Out $2.00/1M" }
                ]
            },
            {
                category: "DeepSeek V4.1 / V4",
                icon: "fas fa-bolt text-cyan-400",
                description: "DeepSeek's OpenAI-compatible V4.1 Flash and V4 Pro models",
                items: [
                    { id: "deepseek-v4.1-flash", implementedAt: "2026-09-13", implementedRank: 9600, quickEmoji: "⚡", apiId: "deepseek-flash", name: "DeepSeek V4.1 Flash", desc: "V4.1 Flash with Vision, 1M context, 384K output, thinking, tools, and JSON.", price: "In $0.003 hit/$0.15 miss, Out $0.60 off-peak" },
                    { id: "deepseek-v4-flash-vision-exp", implementedAt: "2026-08-23", implementedRank: 8260, name: "DeepSeek V4 Flash Vision Exp", desc: "Retired; retained for history.", price: "Retired", deprecated: true },
                    { id: "deepseek-v4-flash-0731", implementedAt: "2026-07-31", implementedRank: 6610, name: "DeepSeek V4 Flash", desc: "Retired; retained for history.", price: "Retired", deprecated: true },
                    { id: "deepseek-v4-flash", implementedAt: "2026-04-26", implementedRank: 4510, name: "DeepSeek V4 Flash Preview", desc: "Retired; retained for history.", price: "Retired", deprecated: true },
                    { id: "deepseek-v4-pro", implementedAt: "2026-04-26", implementedRank: 4511, name: "DeepSeek V4 Pro", desc: "V4 Pro with 1M context, 384K output, thinking, tools, and JSON.", price: "In $0.022 hit/$0.66 miss, Out $1.98 off-peak" }
                ]
            },
            {
                category: "Z.AI GLM",
                icon: "fas fa-brain text-emerald-400",
                description: "Z.AI chat and vision models (Chat Completions API)",
                items: [
                    { id: "glm-5.3", implementedAt: "2026-09-29", implementedRank: 10421, quickEmoji: "🧠", name: "GLM-5.3", desc: "Flagship coding and agent model; 1M context.", price: "In $1.40/1M, Out $4.40/1M" },
                    { id: "glm-5.3-flash", implementedAt: "2026-09-29", implementedRank: 10422, name: "GLM-5.3-Flash", desc: "Fast multimodal model; image input, 1M context.", price: "In $0.15/1M, Out $0.50/1M" },
                    { id: "glm-5.3-flashx", implementedAt: "2026-09-29", implementedRank: 10423, name: "GLM-5.3-FlashX", desc: "Fast multimodal model; image input, 1M context.", price: "In $0.37/1M, Out $1.25/1M" },
                    { id: "glm-5.2", implementedAt: "2026-09-29", implementedRank: 10420, name: "GLM-5.2", desc: "Coding model; 1M context.", price: "In $1.40/1M, Out $4.40/1M" },
                    { id: "glm-5.1", implementedAt: "2026-09-29", implementedRank: 10419, name: "GLM-5.1", desc: "Long-running coding tasks; 200K context.", price: "In $1.40/1M, Out $4.40/1M" },
                    { id: "glm-5", implementedAt: "2026-09-29", implementedRank: 10418, name: "GLM-5", desc: "Reasoning and agentic coding; 200K context.", price: "In $1.00/1M, Out $3.20/1M" },
                    { id: "glm-4.7", implementedAt: "2026-09-29", implementedRank: 10417, name: "GLM-4.7", desc: "Agentic coding; 200K context.", price: "In $0.60/1M, Out $2.20/1M" },
                    { id: "glm-4.7-flashx", implementedAt: "2026-09-29", implementedRank: 10416, name: "GLM-4.7-FlashX", desc: "Fast agentic coding; 200K context.", price: "In $0.07/1M, Out $0.40/1M" },
                    { id: "glm-4.7-flash", implementedAt: "2026-09-29", implementedRank: 10415, name: "GLM-4.7-Flash", desc: "Free lightweight model; 200K context.", price: "Free" },
                    { id: "glm-4.6", implementedAt: "2026-09-29", implementedRank: 10414, name: "GLM-4.6", desc: "Coding and general use; 200K context.", price: "In $0.60/1M, Out $2.20/1M" },
                    { id: "glm-4.5", implementedAt: "2026-09-29", implementedRank: 10413, name: "GLM-4.5", desc: "Reasoning model; 128K context.", price: "In $0.60/1M, Out $2.20/1M" },
                    { id: "glm-4.5-x", implementedAt: "2026-09-29", implementedRank: 10412, name: "GLM-4.5-X", desc: "Fast reasoning model; 128K context.", price: "In $2.20/1M, Out $8.90/1M" },
                    { id: "glm-4.5-air", implementedAt: "2026-09-29", implementedRank: 10411, name: "GLM-4.5-Air", desc: "Cost-effective model; 128K context.", price: "In $0.20/1M, Out $1.10/1M" },
                    { id: "glm-4.5-airx", implementedAt: "2026-09-29", implementedRank: 10410, name: "GLM-4.5-AirX", desc: "Fast lightweight model; 128K context.", price: "In $1.10/1M, Out $4.50/1M" },
                    { id: "glm-4.5-flash", implementedAt: "2026-09-29", implementedRank: 10409, name: "GLM-4.5-Flash", desc: "Free lightweight model; 200K context.", price: "Free" },
                    { id: "glm-4-32b-0414-128k", implementedAt: "2026-09-29", implementedRank: 10408, name: "GLM-4-32B-0414-128K", desc: "Compact general model; 128K context.", price: "In $0.10/1M, Out $0.10/1M" },
                    { id: "glm-4.6v", implementedAt: "2026-09-29", implementedRank: 10407, name: "GLM-4.6V", desc: "Image understanding with tools; 128K context.", price: "In $0.30/1M, Out $0.90/1M" },
                    { id: "glm-4.6v-flashx", implementedAt: "2026-09-29", implementedRank: 10406, name: "GLM-4.6V-FlashX", desc: "Fast image understanding; 128K context.", price: "In $0.04/1M, Out $0.40/1M" },
                    { id: "glm-4.6v-flash", implementedAt: "2026-09-29", implementedRank: 10405, name: "GLM-4.6V-Flash", desc: "Free image understanding; 128K context.", price: "Free" },
                    { id: "glm-4.5v", implementedAt: "2026-09-29", implementedRank: 10404, name: "GLM-4.5V", desc: "Multimodal reasoning; 64K context.", price: "In $0.60/1M, Out $1.80/1M" }
                ]
            },
            {
                category: "Kimi K3",
                icon: "fas fa-brain text-violet-400",
                description: "Moonshot AI's flagship 2.8T-parameter model with 1M context and always-on thinking",
                items: [
                    { id: "kimi-k3", implementedAt: "2026-07-30", implementedRank: 6340, quickEmoji: "🧠", name: "Kimi K3", desc: "Always-reasoning flagship model with 1M context, vision, tool calling.", price: "In $3.00/1M (miss), $0.30/1M (hit), Out $15.00/1M" }
                ]
            },
            {
                category: "Mistral Document OCR",
                icon: "fas fa-file text-orange-300",
                description: "Document OCR (PDF / image / DOCX / PPTX). Not a chat completion model.",
                items: [
                    { id: "mistral-ocr-4-0", implementedAt: "2026-08-15", implementedRank: 8130, quickEmoji: "📄", name: "Mistral OCR 4", desc: "Document AI OCR with markdown, tables, headers/footers, and paragraph bounding boxes. Chat history is not sent.", price: "$4 / 1,000 pages ($5 / 1,000 annotated pages)" }
                ]
            },
            {
                category: "Sarashina (SB Intuitions)",
                icon: "fas fa-globe text-sky-400",
                description: "SB Intuitions Sarashina3 / 3.2 (Chat, Vision, Guard, Embedding, Rerank, Translate, TTS, ASR).",
                items: [
                    { id: "sarashina3.2-mini-thinking", implementedAt: "2026-12-03", implementedRank: 11808, quickEmoji: "🧠", name: "Sarashina3.2 mini thinking", desc: "Thinking (128k, effort, tools).", price: "Free Beta" },
                    { id: "sarashina3.2v-nano-thinking", implementedAt: "2026-12-03", implementedRank: 11807, quickEmoji: "👁️", name: "Sarashina3.2v nano thinking", desc: "Vision thinking (32k, 1 img).", price: "Free Beta" },
                    { id: "sarashina3-nano", implementedAt: "2026-12-03", implementedRank: 11806, quickEmoji: "⚡", name: "Sarashina3 nano", desc: "Fast Japanese chat (128k).", price: "Free Beta" },
                    { id: "sarashina3-guard", implementedAt: "2026-12-03", implementedRank: 11805, quickEmoji: "🛡️", name: "Sarashina3 guard", desc: "Safety guard (64k, T1–T12).", price: "Free Beta" },
                    { id: "sarashina3-embedding", implementedAt: "2026-12-03", implementedRank: 11804, quickEmoji: "📐", name: "Sarashina3 embedding", desc: "1536d embedding (8k).", price: "Free Beta" },
                    { id: "sarashina3-rerank", implementedAt: "2026-12-03", implementedRank: 11803, quickEmoji: "📊", name: "Sarashina3 rerank", desc: "Reranker (1–20 docs).", price: "Free Beta" },
                    { id: "sarashina3.2-translate", implementedAt: "2026-12-03", implementedRank: 11802, quickEmoji: "🌐", name: "Sarashina3.2 translate", desc: "JA↔EN translate (5k chars).", price: "Free Beta" },
                    { id: "sarashina3.2-tts", implementedAt: "2026-12-03", implementedRank: 11801, quickEmoji: "🔊", name: "Sarashina3.2 TTS", desc: "Japanese TTS (2–700 chars).", price: "Free Beta" },
                    { id: "sarashina3.2-asr", implementedAt: "2026-12-03", implementedRank: 11800, quickEmoji: "🎙️", name: "Sarashina3.2 ASR", desc: "Japanese ASR (<=60s audio).", price: "Free Beta" }
                ]
            },
            {
                category: "Anthropic Claude",
                icon: "fas fa-brain text-orange-400",
                description: "Anthropic's latest deep reasoning models",
                items: [
                    { id: "claude-opus-4-6", implementedAt: "2026-05-01", implementedRank: 480, name: "Claude Opus 4.6", desc: "Most capable model for deep reasoning and complex tasks.", price: "In $5.00/1M, Out $25.00/1M" },
                    { id: "claude-sonnet-4-6", implementedAt: "2026-05-01", implementedRank: 481, name: "Claude Sonnet 4.6", desc: "Excellent balance of speed and intelligence with adaptive thinking.", price: "In $3.00/1M, Out $15.00/1M" }
                ]
            },
            {
                category: "Audio (TTS)",
                icon: "fas fa-microphone text-red-400",
                description: "Text-to-Speech models",
                items: [
                    { id: "gemini-3.8-flash-tts", implementedAt: "2026-09-29", implementedRank: 10423, quickEmoji: "🗣️", name: "Gemini 3.8 Flash TTS", desc: "Studio-grade expressive Google TTS with long-form multi-speaker stability.", price: "Text In $0.50/1M, Audio Out $9.00/1M" },
                    { id: "gemini-3.8-flash-lite-tts", implementedAt: "2026-09-29", implementedRank: 10424, name: "Gemini 3.8 Flash-Lite TTS", desc: "Fast, cost-efficient Google TTS for high-volume speech.", price: "Text In $0.50/1M, Audio Out $6.00/1M" },
                    { id: "gemini-3.1-flash-tts-preview", implementedAt: "2026-04-17", implementedRank: 4250, name: "Gemini 3.1 Flash TTS", desc: "Google TTS (Preview).", price: "Text In $1.00/1M, Audio Out $20.00/1M" },
                    { id: "gpt-4o-mini-tts", implementedAt: "2026-03-01", implementedRank: 250, name: "GPT-4o Mini TTS", desc: "OpenAI TTS.", price: "Text In $0.60/1M, Audio Out $12.00/1M" },
                    { id: "gemini-2.5-flash-preview-tts", implementedAt: "2026-02-10", implementedRank: 160, name: "Gemini 2.5 Flash TTS", desc: "Google TTS (Preview).", price: "Text In $0.50/1M, Audio Out $10.00/1M" },
                    { id: "gemini-2.5-pro-preview-tts", implementedAt: "2026-02-10", implementedRank: 161, name: "Gemini 2.5 Pro TTS", desc: "Google TTS Pro (Preview).", price: "Text In $1.00/1M, Audio Out $20.00/1M" },
                    { id: "google-tts-studio", implementedAt: "2026-01-20", implementedRank: 110, name: "Google TTS (Studio)", desc: "High fidelity studio voices.", price: "$160 / 1M chars" },
                    { id: "google-tts-neural", implementedAt: "2026-01-20", implementedRank: 111, name: "Google TTS (Neural2)", desc: "Standard neural voices.", price: "$16 / 1M chars" },
                    { id: "grok-tts", implementedAt: "2026-05-27", implementedRank: 5560, quickEmoji: "🔊", name: "Grok TTS", desc: "xAI Text-to-Speech with expressive voices.", price: "$15.00 / 1M chars" }
                ]
            },
            {
                category: "OpenAI Transcription",
                icon: "fas fa-closed-captioning text-emerald-400",
                description: "Speech-to-text models (audio in / text out)",
                items: [
                    { id: "gpt-transcribe", implementedAt: "2026-07-29", implementedRank: 6330, name: "GPT Transcribe", desc: "High-accuracy file and committed-turn transcription.", price: "$0.0045 / minute" },
                    { id: "gpt-live-transcribe", implementedAt: "2026-07-29", implementedRank: 6331, name: "GPT Live Transcribe", desc: "Low-latency realtime transcription.", price: "$0.017 / minute" }
                ]
            },
            {
                category: "Realtime Audio (STS)",
                icon: "fas fa-headset text-cyan-400",
                description: "Realtime voice models (audio in / audio out)",
                items: [
                    { id: "gpt-live-1.2", implementedAt: "2026-12-19", implementedRank: 12442, quickEmoji: "📞", name: "GPT-Live 1.2", desc: "Full-duplex voice model with live video capability (WebRTC), speech eagerness control, and expanded regional voices; reasoning is delegated to GPT-5.6 Luna.", price: "$0.05 / min audio ($0.07 / min video) + backend usage" },
                    { id: "gpt-live-1.1", implementedAt: "2026-12-19", implementedRank: 12443, quickEmoji: "📞", name: "GPT-Live 1.1", desc: "Full-duplex voice model with improved multilingual consistency, speech eagerness control, and expanded regional voices; reasoning is delegated to GPT-5.6 Luna.", price: "$0.05 / minute + backend usage" },
                    { id: "gpt-live-1", implementedAt: "2026-09-29", implementedRank: 10425, quickEmoji: "📞", name: "GPT-Live 1", desc: "Full-duplex voice conversations with smooth interruption handling; reasoning is delegated to GPT-5.6 Luna.", price: "$0.05 / minute + backend usage" },
                    { id: "gpt-realtime-2.1", implementedAt: "2026-09-29", implementedRank: 10421, quickEmoji: "🎙️", name: "OpenAI Realtime 2.1", desc: "Speech-to-speech reasoning model with improved alphanumeric recognition, noise handling and interruptions.", price: "Audio In $32/1M, Audio Out $64/1M" },
                    { id: "gpt-realtime-2.1-mini", implementedAt: "2026-09-29", implementedRank: 10422, name: "OpenAI Realtime 2.1 Mini", desc: "Faster, lower-cost realtime voice model.", price: "Audio In $10/1M, Audio Out $20/1M" },
                    { id: "gpt-realtime-2", implementedAt: "2026-05-11", implementedRank: 5080, name: "OpenAI Realtime 2", desc: "Previous-generation speech-to-speech reasoning model.", price: "Audio In $32/1M, Audio Out $64/1M" },
                    { id: "gpt-realtime-translate", implementedAt: "2026-05-11", implementedRank: 5081, name: "OpenAI Realtime Translate", desc: "Streaming speech-to-speech translation.", price: "$0.034 / minute" },
                    { id: "gpt-realtime-whisper", implementedAt: "2026-05-11", implementedRank: 5082, name: "OpenAI Realtime Whisper", desc: "Streaming speech-to-text (transcription).", price: "$0.017 / minute" },
                    { id: "gpt-realtime-1.5", implementedAt: "2026-02-24", implementedRank: 2530, name: "OpenAI Realtime 1.5", desc: "Latest OpenAI speech-to-speech flagship model.", price: "Audio In $32/1M, Audio Out $64/1M" },
                    { id: "gpt-realtime", implementedAt: "2026-02-24", implementedRank: 2531, name: "OpenAI Realtime", desc: "OpenAI realtime speech-to-speech model.", price: "Audio In $32/1M, Audio Out $64/1M" },
                    { id: "gpt-realtime-mini", implementedAt: "2026-02-24", implementedRank: 2532, name: "OpenAI Realtime Mini", desc: "Lower-latency, smaller realtime model.", price: "Audio In $10/1M, Audio Out $20/1M" },
                    { id: "gemini-2.5-flash-native-audio-preview-12-2025", implementedAt: "2026-01-15", implementedRank: 90, name: "Gemini 2.5 Flash Native Audio (Live)", desc: "Google Live native audio model.", price: "Audio In $3.00/1M, Audio Out $12.00/1M" },
                    { id: "gemini-3.1-flash-live-preview", implementedAt: "2026-03-29", implementedRank: 3870, name: "Gemini 3.1 Flash Live", desc: "Google Live native audio model.", price: "Audio In $3.00/1M (~$0.005/min), Out $12.00/1M" },
                    { id: "gemini-3.8-live", implementedAt: "2026-09-20", implementedRank: 9181, quickEmoji: "🔴", name: "Gemini 3.8 Flash Live", desc: "Low-latency audio-to-audio Live API model with interleaved reasoning and asynchronous function calling.", price: "See Gemini API pricing" },
                    { id: "gemini-3.8-live-extended-thinking", implementedAt: "2026-09-20", implementedRank: 9182, quickEmoji: "🧠", name: "Gemini 3.8 Live Extended Thinking", desc: "Live audio-to-audio model with configurable background reasoning for complex multi-step interactions.", price: "See Gemini API pricing" },
                    { id: "gemini-3.5-live-translate-preview", implementedAt: "2026-08-25", implementedRank: 8523, quickEmoji: "🌐", name: "Gemini 3.5 Live Translate", desc: "Low-latency real-time speech-to-speech translation supporting 70+ languages.", price: "Audio In $3.50/1M, Audio Out $21.00/1M" },
                    { id: "grok-voice-3.0", implementedAt: "2026-10-15", implementedRank: 10911, quickEmoji: "🎤", name: "Grok Voice 3.0", desc: "Current xAI speech-to-speech model.", price: "$0.08 / min ($4.80 / hr) audio + $0.004 / text input" },
                    { id: "grok-voice-think-fast-2.0", implementedAt: "2026-08-25", implementedRank: 8502, name: "Grok Voice Think Fast 2.0", desc: "Previous xAI speech-to-speech model.", price: "$0.08 / min ($4.80 / hr) audio + $0.004 / text input" },
                    { id: "grok-voice-transcribe-2.0", implementedAt: "2026-09-24", implementedRank: 10261, name: "Grok Voice Transcribe 2.0 (Live)", desc: "xAI streaming speech-to-text.", price: "$0.20 / hr" },
                    { id: "grok-voice-transcribe-2.0-file", implementedAt: "2026-10-09", implementedRank: 10721, name: "Grok Voice Transcribe 2.0", desc: "xAI speech-to-text for recorded clips and files.", price: "$0.10 / hr" },
                    { id: "grok-voice-latest", implementedAt: "2026-05-27", implementedRank: 5550, name: "Grok Voice Latest", desc: "Alias for Grok Voice 3.0.", price: "$0.08 / min ($4.80 / hr) audio + $0.004 / text input" },
                    { id: "grok-voice-think-fast-1.0", implementedAt: "2026-05-11", implementedRank: 5140, name: "Grok Voice Think Fast 1.0", desc: "Deprecated xAI realtime voice model retained for history compatibility.", price: "$0.05 / min ($3.00 / hr)", deprecated: true },
                    { id: "grok-voice-fast-1.0", implementedAt: "2026-05-01", implementedRank: 500, name: "Grok Voice Fast 1.0", desc: "Legacy xAI realtime voice model retained for history compatibility.", price: "$0.05 / min ($3.00 / hr)", deprecated: true },
                    { id: "grok-voice-agent", implementedAt: "2026-04-01", implementedRank: 380, name: "Grok Voice Agent", desc: "xAI realtime voice agent API.", price: "$0.05 / min (Realtime)", deprecated: true }
                ]
            },
            {
                category: "Gemini Agent / Specialized",
                icon: "fas fa-robot text-indigo-400",
                description: "Gemini agent and specialized models",
                items: [
                    { id: "gemini-robotics-er-2-preview", implementedAt: "2026-08-25", implementedRank: 8515, name: "Gemini Robotics ER 2", desc: "Embodied reasoning model for robots with advanced video understanding.", price: "In $2.00/1M, Out $8.00/1M" },
                    { id: "deep-research-preview-04-2026", implementedAt: "2026-08-25", implementedRank: 8514, quickEmoji: "🔎", name: "Gemini Deep Research", desc: "Agentic multi-step research producing comprehensive cited reports.", price: "Standard Gemini rates + tool usage fees" },
                    { id: "deep-research-max-preview-04-2026", implementedAt: "2026-08-25", implementedRank: 8513, name: "Gemini Deep Research Max", desc: "Maximum-comprehension research agent over hundreds of sources.", price: "Standard Gemini rates + tool usage fees" },
                    { id: "antigravity-preview-05-2026", implementedAt: "2026-08-25", implementedRank: 8512, name: "Antigravity Agent", desc: "Managed agent that plans, runs code, manages files, and browses the web in a sandbox.", price: "Standard Gemini rates (sandbox compute free during preview)" },
                    { id: "gemini-2.5-computer-use-preview-10-2025", implementedAt: "2026-08-25", implementedRank: 8511, name: "Gemini 2.5 Computer Use", desc: "Browser / desktop control agent model for UI automation.", price: "In $1.25/1M (≤200k), Out $10.00/1M (≤200k)" },
                    { id: "gemini-embedding-2", implementedAt: "2026-08-25", implementedRank: 8510, name: "Gemini Embedding 2", desc: "Multimodal embedding model (text / image / audio / video / PDF).", price: "Text In $0.20/1M, Image $0.45/1M" }
                ]
            },
            {
                category: "Ideogram",
                icon: "fas fa-paint-brush text-pink-400",
                description: "Ideogram image generation with strong text rendering. Ideogram 4.6 and 4.5 also support multi-turn precise editing.",
                items: [
                    { id: "ideogram-4.6", implementedAt: "2026-11-28", implementedRank: 11700, quickEmoji: "🖼️", name: "Ideogram 4.6", desc: "Newest Ideogram model: native up to 4K generation and multi-step precise editing that keeps unedited pixels intact.", price: "from $0.008 / image (up to 2K very low) to $0.60 / image (4K high edit)" },
                    { id: "ideogram-4.5", implementedAt: "2026-10-03", implementedRank: 10474, quickEmoji: "🖼️", name: "Ideogram 4.5", desc: "Latest Ideogram model: native 2K generation and precise multi-turn editing that keeps unedited pixels intact.", price: "from $0.008 / image (1K very low) to $0.22 / image (2K high)" },
                    { id: "ideogram-4.0", implementedAt: "2026-10-03", implementedRank: 10473, name: "Ideogram 4.0", desc: "Previous-generation Ideogram model with up to 2K output and structured prompts. Text-to-image only.", price: "Priced per image by rendering speed" },
                    { id: "ideogram-3.0", implementedAt: "2026-10-03", implementedRank: 10472, name: "Ideogram 3.0", desc: "Text-to-image with style types and negative prompts. Text-to-image only.", price: "Priced per image by rendering speed" },
                    { id: "ideogram-2a", implementedAt: "2026-10-03", implementedRank: 10471, name: "Ideogram 2a", desc: "Fast, lower-cost Ideogram 2 model. Text-to-image only.", price: "Priced per image by rendering speed" },
                    { id: "ideogram-2.0", implementedAt: "2026-10-03", implementedRank: 10470, name: "Ideogram 2.0", desc: "Ideogram 2.0 with style types and negative prompts. Text-to-image only.", price: "Priced per image by rendering speed" }
                ]
            },
            {
                category: "Local Image Upscaler",
                icon: "fas fa-wand-magic-sparkles text-sky-400",
                description: "100% on-device client-side image super-resolution & denoising (zero server processing, no API key required).",
                items: [
                    { id: "waifu2x", implementedAt: "2026-12-09", implementedRank: 12000, quickEmoji: "✨", name: "Waifu2x (Local)", desc: "On-device Waifu2x super-resolution & denoising (SwinUNet / CUNet, art / art_scan / photo, 1x–4x, WebGPU/WASM). Zero server processing.", price: "Free (On-Device)" },
                    { id: "realesrgan", implementedAt: "2026-12-09", implementedRank: 12001, quickEmoji: "🔍", name: "Real-ESRGAN (Local)", desc: "On-device Real-ESRGAN super-resolution (General v3 with denoise strength, x4plus, x2plus, Anime 6B, AnimeVideo v3, 1x–4x, WebGPU/WASM). Zero server processing.", price: "Free (On-Device)" }
                ]
            },
            {
                category: "Grok Imagine",
                icon: "fas fa-magic text-blue-400",
                description: "Grok generation models",
                items: [
                    { id: "grok-imagine-image-2.0", implementedAt: "2026-08-22", implementedRank: 8250, quickEmoji: "🎨", name: "Grok Imagine Image 2.0", desc: "Precise image generation and editing with 1K/2K output and low/medium quality control.", price: "from $0.04 / image" },
                    { id: "grok-imagine-image-quality", implementedAt: "2026-05-09", implementedRank: 5020, name: "Grok Imagine Image Quality", desc: "Next-gen Grok image generation with 1K/2K support.", price: "$0.05 / image" },
                    { id: "grok-imagine-image", implementedAt: "2026-01-30", implementedRank: 520, name: "Grok Imagine Image", desc: "Latest Grok image generation.", price: "$0.02 / image" },
                    { id: "grok-imagine-image-pro", implementedAt: "2026-02-01", implementedRank: 530, name: "Grok Imagine Image Pro", desc: "Discontinued by xAI. Retained for chat history compatibility.", price: "$0.07 / image", deprecated: true },
                    { id: "grok-imagine-video-1.5-lite", implementedAt: "2026-10-20", implementedRank: 11061, quickEmoji: "🎬", name: "Grok Imagine Video 1.5 Lite", desc: "Low-cost text/image-to-video with lip-synced audio, 1–15 seconds. 1080p is upscaled from 720p. No reference images, voice references, or keyframes.", price: "480p $0.02/s, 720p $0.03/s, 1080p $0.14/s; image input $0.01/image" },
                    { id: "grok-imagine-video-1.5", implementedAt: "2026-08-25", implementedRank: 8501, quickEmoji: "🎬", name: "Grok Imagine Video 1.5", desc: "Current xAI video generation model with 1080p text/image-to-video support.", price: "$0.080 / second" },
                    { id: "grok-imagine-video", implementedAt: "2026-01-30", implementedRank: 530, name: "Grok Imagine Video", desc: "Legacy Grok video generation.", price: "$0.05 / second" }
                ]
            },
            {
                category: "xAI Grok",
                icon: "fas fa-rocket text-white",
                description: "Models by xAI",
                items: [
                    { id: "grok-4.6", implementedAt: "2026-08-19", implementedRank: 8161, name: "Grok 4.6", desc: "Frontier model for coding, agentic tasks, and knowledge work.", price: "In $2.00/1M, Out $6.00/1M" },
                    { id: "grok-4.5", implementedAt: "2026-08-19", implementedRank: 8160, name: "Grok 4.5", desc: "Intelligent coding model for agentic software and engineering tasks.", price: "In $2.00/1M, Out $6.00/1M" },
                    { id: "grok-4.3", implementedAt: "2026-05-27", implementedRank: 5530, name: "Grok 4.3", desc: "Most intelligent and fastest flagship model.", price: "In $1.25/1M, Out $2.50/1M" },
                    { id: "grok-build-0.1", implementedAt: "2026-05-27", implementedRank: 5520, quickEmoji: "🛠️", name: "Grok Build 0.1 (Coding)", desc: "Fast agentic coding model with vision and reasoning support.", price: "In $1.00/1M, Out $2.00/1M" },
                    { id: "grok-4.20-0309-reasoning", implementedAt: "2026-08-25", implementedRank: 8503, name: "Grok 4.20 (Reasoning, 0309)", desc: "Dated Grok 4.20 reasoning release.", price: "In $1.25/1M, Out $2.50/1M" },
                    { id: "grok-4.20-0309-non-reasoning", implementedAt: "2026-08-25", implementedRank: 8504, name: "Grok 4.20 (Non-Reasoning, 0309)", desc: "Dated Grok 4.20 standard release.", price: "In $1.25/1M, Out $2.50/1M" },
                    { id: "grok-4.20-multi-agent-0309", implementedAt: "2026-08-25", implementedRank: 8505, name: "Grok 4.20 Multi-Agent (0309)", desc: "Dated Grok 4.20 multi-agent release.", price: "In $1.25/1M, Out $2.50/1M" },
                    { id: "grok-4.20-reasoning", implementedAt: "2026-04-09", implementedRank: 4000, name: "Grok 4.20 (Reasoning)", desc: "Flagship reasoning model.", price: "In $1.25/1M, Out $2.50/1M" },
                    { id: "grok-4.20-non-reasoning", implementedAt: "2026-04-09", implementedRank: 4001, name: "Grok 4.20 (Non-Reasoning)", desc: "Flagship standard model.", price: "In $1.25/1M, Out $2.50/1M" },
                    { id: "grok-4.20-multi-agent", implementedAt: "2026-04-09", implementedRank: 4002, name: "Grok 4.20 Multi-Agent", desc: "Agentic flagship model.", price: "In $1.25/1M, Out $2.50/1M" },
                    { id: "grok-4-1-fast-reasoning", implementedAt: "2026-03-01", implementedRank: 280, name: "Grok 4.1 Fast (Reasoning)", desc: "Fast with reasoning capabilities.", price: "In $0.20/1M, Out $0.50/1M", deprecated: true },
                    { id: "grok-4-1-fast-non-reasoning", implementedAt: "2026-03-01", implementedRank: 281, name: "Grok 4.1 Fast (Non-Reasoning)", desc: "Fast standard model.", price: "In $0.20/1M, Out $0.50/1M", deprecated: true },
                    { id: "grok-4-fast-reasoning", implementedAt: "2026-02-01", implementedRank: 150, name: "Grok 4 Fast (Reasoning)", desc: "Previous gen reasoning.", price: "In $0.20/1M, Out $0.50/1M", deprecated: true },
                    { id: "grok-4-fast-non-reasoning", implementedAt: "2026-02-01", implementedRank: 151, name: "Grok 4 Fast (Non-Reasoning)", desc: "Previous gen standard.", price: "In $0.20/1M, Out $0.50/1M", deprecated: true }
                ]
            }
        ];


        const WELCOME_QUICK_START_LIMIT = 5;
        const listModelsFlat = () => {
            const out = [];
            MODELS.forEach((group) => {
                (group.items || []).forEach((item) => {
                    if (item && item.id) out.push(item);
                });
            });
            return out;
        };
        const compareModelsByImplementedAt = (a, b) => {
            const da = String(a && a.implementedAt || '');
            const db = String(b && b.implementedAt || '');
            if (da !== db) return db.localeCompare(da);
            const ra = Number(a && a.implementedRank || 0);
            const rb = Number(b && b.implementedRank || 0);
            if (ra !== rb) return rb - ra;
            return String(a && a.id || '').localeCompare(String(b && b.id || ''));
        };
        const getRecentModelsForQuickStart = (limit = WELCOME_QUICK_START_LIMIT) => {
            return listModelsFlat()
                .filter((m) => m && m.id && !m.deprecated && m.implementedAt)
                .sort(compareModelsByImplementedAt)
                .slice(0, Math.max(0, Number(limit) || 0));
        };
        const renderWelcomeQuickStart = () => {
            const grid = get('welcome-quick-start');
            if (!grid) return;
            const models = getRecentModelsForQuickStart(WELCOME_QUICK_START_LIMIT);
            const render = (presets) => {
                const presetButtons = presets.map((p, idx) => `<button type="button" class="welcome-btn p-3 rounded text-sm text-left transition btn-hover slide-in-animate" style="animation-delay:${(0.1 + idx * 0.02).toFixed(2)}s" onclick="applyPromptPreset('${String(p.id).replace(/'/g, "\\'")}')">⚙ ${escapeHtml(p.name)}</button>`);
                const remaining = Math.max(0, WELCOME_QUICK_START_LIMIT - presetButtons.length);
                const modelButtons = models.slice(0, remaining).map((m, idx) => {
                const delay = (0.1 + idx * 0.02).toFixed(2);
                const emoji = m.quickEmoji ? `${escapeHtml(String(m.quickEmoji))} ` : '';
                const name = escapeHtml(String(m.name || m.id));
                const id = String(m.id).replace(/\\/g, '\\\\').replace(/'/g, "\\'");
                return `<button type="button" class="welcome-btn p-3 rounded text-sm text-left transition btn-hover slide-in-animate" style="animation-delay: ${delay}s" onclick="quickStart('${id}')">${emoji}${name}</button>`;
                });
                const manage = `<button type="button" class="text-xs text-gray-400 hover:text-white" onclick="managePromptPresets()">${presets.length ? 'プリセットを管理' : '設定プリセットを作成'}</button>`;
                grid.innerHTML = [...presetButtons, ...modelButtons].join('') + `<div class="col-span-full text-center pt-1">${manage}</div>`;
            };
            fetch('/api/prompt-presets').then(r => r.ok ? r.json() : {presets: []}).then(data => render(Array.isArray(data.presets) ? data.presets : [])).catch(() => render([]));
        };

        const normalizeModelApiKeyMap = (raw) => {
            if (!raw || typeof raw !== 'object') return {};
            const out = {};
            Object.entries(raw).forEach(([modelId, apiKey]) => {
                const mk = String(modelId || '').trim();
                const kv = String(apiKey || '').trim();
                if (!mk || !kv) return;
                out[mk] = kv;
            });
            return out;
        };
        const MODEL_NAME_BY_ID = (() => {
            const map = new Map();
            MODELS.forEach((group) => {
                (group.items || []).forEach((item) => {
                    const id = String(item.id || '').trim();
                    if (!id || map.has(id)) return;
                    map.set(id, String(item.name || id));
                });
            });
            return map;
        })();
        const getModelNameById = (modelId) => {
            const mk = String(modelId || '').trim();
            if (!mk) return '';
            return MODEL_NAME_BY_ID.get(mk) || mk;
        };
        const maskApiKeyPreview = (key) => {
            const txt = String(key || '');
            if (!txt) return '';
            if (txt.length <= 8) return '********';
            return `${txt.slice(0, 4)}...${txt.slice(-4)}`;
        };
        const isGeminiApiModel = (modelId) => {
            const id = String(modelId || '').toLowerCase().trim();
            return id.startsWith('gemini') || id.startsWith('veo-') || id.startsWith('lyria-') || id.startsWith('deep-research-') || id.startsWith('antigravity-');
        };
        const currentGeminiBackend = () => {
            const el = get('set-gemini-backend');
            return normalizeGeminiBackend(el ? el.value : 'gemini_api');
        };
        const geminiFreeTierChecked = () => {
            const el = get('enable-gemini-free-tier');
            return !!(el && el.checked);
        };
        const getModelProviderInfo = (modelId) => {
            const id = String(modelId || '').toLowerCase().trim();
            if (!id) return null;
            if (isGeminiApiModel(id)) {
                if (geminiFreeTierChecked() && currentGeminiBackend() !== 'vertex_ai') {
                    return { provider: 'gemini', keyField: 'gemini_free_key', inputId: 'set-gemini-free', label: 'Gemini API Key（無料枠）' };
                }
                return { provider: 'gemini', keyField: 'gemini_key', inputId: 'set-gemini', label: 'Gemini API Key（有料枠）' };
            }
            if (id.startsWith('gpt') || id.startsWith('o1') || id.startsWith('o3')) return { provider: 'openai', keyField: 'openai_key', inputId: 'set-openai', label: 'OpenAI API Key' };
            if (id.startsWith('deepseek')) return { provider: 'deepseek', keyField: 'deepseek_key', inputId: 'set-deepseek', label: 'DeepSeek API Key' };
            if (id.startsWith('glm-')) return { provider: 'zai', keyField: 'zai_key', inputId: 'set-zai', label: 'Z.AI API Key' };
            if (id.startsWith('kimi')) return { provider: 'kimi', keyField: 'kimi_key', inputId: 'set-kimi', label: 'Kimi (Moonshot) API Key' };
            if (id.startsWith('mistral')) return { provider: 'mistral', keyField: 'mistral_key', inputId: 'set-mistral', label: 'Mistral API Key' };
            if (id.startsWith('ideogram')) return { provider: 'ideogram', keyField: 'ideogram_key', inputId: 'set-ideogram', label: 'Ideogram API Key' };
            if (id.startsWith('sarashina')) return { provider: 'sarashina', keyField: 'sarashina_key', inputId: 'set-sarashina', label: 'Sarashina API Key' };
            if (id.startsWith('claude')) return { provider: 'anthropic', keyField: 'anthropic_key', inputId: 'set-anthropic', label: 'Anthropic API Key' };
            if (id.startsWith('grok')) return { provider: 'xai', keyField: 'xai_key', inputId: 'set-xai', label: 'xAI (Grok) API Key' };
            if (id.startsWith('google')) return { provider: 'google', keyField: 'google_key', inputId: 'set-google-key', label: 'Google API Key (TTS)' };
            return { provider: 'openai', keyField: 'openai_key', inputId: 'set-openai', label: 'OpenAI API Key' };
        };
        const setModelApiKeyPanelOpen = (open) => {
            const panel = get('model-api-keys-panel');
            const btn = get('toggle-model-api-keys-btn');
            if (!panel || !btn) return;
            const show = !!open;
            panel.classList.toggle('hidden', !show);
            btn.innerText = show ? 'モデル別APIキー設定を閉じる' : 'モデル別のAPIキーを設定する';
        };
        const syncModelApiKeyModelOptions = () => {
            const select = get('model-api-key-model');
            if (!select) return;
            const prev = select.value || '';
            select.innerHTML = '';
            const first = document.createElement('option');
            first.value = '';
            first.textContent = 'モデルを選択';
            select.appendChild(first);
            MODELS.forEach((group) => {
                const items = Array.isArray(group.items) ? group.items.filter(m => !m.deprecated) : [];
                if (!items.length) return;
                const optgroup = document.createElement('optgroup');
                optgroup.label = String(group.category || 'Models');
                items.forEach((item) => {
                    const id = String(item.id || '').trim();
                    if (!id) return;
                    const op = document.createElement('option');
                    op.value = id;
                    op.textContent = `${String(item.name || id)} (${id})`;
                    optgroup.appendChild(op);
                });
                if (optgroup.children.length > 0) select.appendChild(optgroup);
            });
            if (prev) {
                const hasPrev = Array.from(select.options).some((op) => op.value === prev);
                if (hasPrev) select.value = prev;
            }
        };
        const renderModelApiKeyList = () => {
            const list = get('model-api-key-list');
            if (!list) return;
            modelApiKeyMap = normalizeModelApiKeyMap(modelApiKeyMap);
            const entries = Object.entries(modelApiKeyMap).sort((a, b) => a[0].localeCompare(b[0]));
            list.innerHTML = '';
            if (!entries.length) {
                const empty = document.createElement('div');
                empty.className = 'text-[11px] text-gray-500';
                empty.textContent = 'モデル別キーは未設定です。';
                list.appendChild(empty);
                return;
            }
            entries.forEach(([modelId, key]) => {
                const row = document.createElement('div');
                row.className = 'flex items-center justify-between gap-3 rounded border border-gray-700 bg-gray-900/70 px-3 py-2';
                const left = document.createElement('div');
                left.className = 'min-w-0';
                const title = document.createElement('div');
                title.className = 'text-[11px] text-gray-200 truncate';
                title.textContent = `${getModelNameById(modelId)} (${modelId})`;
                const keyView = document.createElement('div');
                keyView.className = 'text-[10px] text-cyan-300 font-mono';
                keyView.textContent = maskApiKeyPreview(key);
                left.appendChild(title);
                left.appendChild(keyView);
                const delBtn = document.createElement('button');
                delBtn.type = 'button';
                delBtn.className = 'text-[10px] bg-red-700/80 hover:bg-red-600 text-white px-2 py-1 rounded font-bold btn-hover shrink-0';
                delBtn.textContent = '削除';
                delBtn.onclick = () => {
                    delete modelApiKeyMap[modelId];
                    renderModelApiKeyList();
                    showToast(`モデル別APIキーを削除: ${modelId}`, 'success');
                };
                row.appendChild(left);
                row.appendChild(delBtn);
                list.appendChild(row);
            });
        };
        const bindModelApiKeySettingsControls = () => {
            const toggleBtn = get('toggle-model-api-keys-btn');
            if (toggleBtn && !toggleBtn.dataset.bound) {
                toggleBtn.dataset.bound = '1';
                toggleBtn.addEventListener('click', () => {
                    const panel = get('model-api-keys-panel');
                    setModelApiKeyPanelOpen(panel ? panel.classList.contains('hidden') : true);
                });
            }
            const addBtn = get('model-api-key-apply-btn');
            if (addBtn && !addBtn.dataset.bound) {
                addBtn.dataset.bound = '1';
                addBtn.addEventListener('click', () => {
                    const modelSel = get('model-api-key-model');
                    const keyInput = get('model-api-key-input');
                    const modelId = modelSel ? String(modelSel.value || '').trim() : '';
                    const keyVal = keyInput ? String(keyInput.value || '').trim() : '';
                    if (!modelId) {
                        showToast('モデルを選択してください', 'error', true);
                        return;
                    }
                    if (!keyVal) {
                        showToast('APIキーを入力してください', 'error', true);
                        return;
                    }
                    modelApiKeyMap = normalizeModelApiKeyMap(modelApiKeyMap);
                    modelApiKeyMap[modelId] = keyVal;
                    if (keyInput) keyInput.value = '';
                    renderModelApiKeyList();
                    showToast(`モデル別APIキーを設定: ${modelId}`, 'success');
                });
            }
            const keyInput = get('model-api-key-input');
            if (keyInput && !keyInput.dataset.bound) {
                keyInput.dataset.bound = '1';
                keyInput.addEventListener('keydown', (e) => {
                    if (e.key === 'Enter') {
                        e.preventDefault();
                        const addBtnEl = get('model-api-key-apply-btn');
                        if (addBtnEl) addBtnEl.click();
                    }
                });
            }
            syncModelApiKeyModelOptions();
            renderModelApiKeyList();
            setModelApiKeyPanelOpen(false);
        };


        // endregion
        // region: Model tags, slash commands, and AI settings conversation
        let activeModelTag = 'all';
        const MODEL_TAGS = ['all','openai','gemini','anthropic','kimi','deepseek','zai','mistral','ideogram','xai','image','video','audio','music','transcription','ocr','reasoning','fast','agent','agentic view'];

        // Slash command system (extensible command palette triggered by / in prompt bar)
        const MINIMAL_SLASH_COMMANDS = [
            { id: 'options', label: '/options', description: '＋メニューを開く', icon: 'fa-plus', kind: 'minimal', action: 'options' },
            { id: 'attach', label: '/attach', description: 'ファイル添付を開く', icon: 'fa-paperclip', kind: 'minimal', itemKey: 'attach' },
            { id: 'voice', label: '/voice', description: 'Voice Inputを開始・停止', icon: 'fa-microphone', kind: 'minimal', itemKey: 'voice-input' },
            { id: 'paste', label: '/paste', description: 'リッチ貼り付けを開く', icon: 'fa-paste', kind: 'minimal', itemKey: 'rich-paste' },
            { id: 'canvas', label: '/canvas', description: 'Canvasを切り替える（on / off）', icon: 'fa-window-restore', kind: 'minimal', itemKey: 'canvas' },
            { id: 'coding', label: '/coding', description: 'Codingを切り替える（on / off）', icon: 'fa-code-branch', kind: 'minimal', itemKey: 'coding' },
            { id: 'fast', label: '/fast', description: '高速モードを切り替える（on / off）', icon: 'fa-bolt', kind: 'minimal', itemKey: 'fast' },
            { id: 'gemini-free', label: '/gemini-free', description: 'Gemini無料枠APIを切り替える（on / off）', icon: 'fa-tag', kind: 'minimal', itemKey: 'gemini-free' },
            { id: 'gemini-flex', label: '/gemini-flex', description: 'Gemini Flex推論（低優先度・50%料金）を切り替える（on / off）', icon: 'fa-gauge-simple-high', kind: 'minimal', itemKey: 'gemini-flex' },
            { id: 'search', label: '/search', description: 'Searchを切り替える（on / off）', icon: 'fa-search', kind: 'minimal', itemKey: 'search' },
            { id: 'urls', label: '/urls', description: 'URLsを切り替える（on / off）', icon: 'fa-link', kind: 'minimal', itemKey: 'urls' },
            { id: 'maps', label: '/maps', description: 'Mapsを切り替える（on / off）', icon: 'fa-map-location-dot', kind: 'minimal', itemKey: 'maps' },
            { id: 'python', label: '/python', description: 'Pythonを切り替える（on / off）', icon: 'fa-code', kind: 'minimal', itemKey: 'python' },
            { id: 'file', label: '/file', description: 'Fileを切り替える（on / off）', icon: 'fa-file-lines', kind: 'minimal', itemKey: 'file' },
            { id: 'mcp', label: '/mcp', description: 'MCPを切り替える（on / off）', icon: 'fa-plug', kind: 'minimal', itemKey: 'mcp' },
            { id: 'sysprompt', label: '/sysprompt', description: 'SysPromptを切り替える（on / off）', icon: 'fa-terminal', kind: 'minimal', itemKey: 'sysprompt' },
            { id: 'thinking', label: '/thinking', description: 'Thinkingの値を選択（off / min / low / mid / high / xhigh / max）', icon: 'fa-brain', kind: 'minimal', itemKey: 'thinking', requiresArgument: true, autocompleteArgument: true },
            { id: 'thinking-off', label: '/thinking off', description: 'ThinkingをOFFにする', icon: 'fa-brain', kind: 'minimal', itemKey: 'thinking', presetArgument: 'off' },
            { id: 'thinking-min', label: '/thinking min', description: 'ThinkingをMinにする', icon: 'fa-brain', kind: 'minimal', itemKey: 'thinking', presetArgument: 'min' },
            { id: 'thinking-low', label: '/thinking low', description: 'ThinkingをLowにする', icon: 'fa-brain', kind: 'minimal', itemKey: 'thinking', presetArgument: 'low' },
            { id: 'thinking-mid', label: '/thinking mid', description: 'ThinkingをMidにする', icon: 'fa-brain', kind: 'minimal', itemKey: 'thinking', presetArgument: 'mid' },
            { id: 'thinking-high', label: '/thinking high', description: 'ThinkingをHighにする', icon: 'fa-brain', kind: 'minimal', itemKey: 'thinking', presetArgument: 'high' },
            { id: 'safety', label: '/safety', description: 'Safetyを調整', icon: 'fa-shield-halved', kind: 'minimal', itemKey: 'safety', requiresArgument: true, argumentHint: 'Safetyを入力（default / none）...' },
            { id: 'promptcache', label: '/promptcache', description: 'PromptCacheを切り替える（on / off）', icon: 'fa-database', kind: 'minimal', itemKey: 'promptcache' },
            { id: 'compress', label: '/compress', description: 'Compressを切り替える（on / off）', icon: 'fa-compress-alt', kind: 'minimal', itemKey: 'compress' },
            { id: 'tempchat', label: '/tempchat', description: '一時チャットを切り替える（on / off）', icon: 'fa-hourglass-half', kind: 'minimal', itemKey: 'tempchat' }
        ];
        const SLASH_COMMANDS = [
            {
                id: 'settings',
                label: '/settings',
                description: 'AIで自然言語を使って設定を変更（現在選択中のモデルを使用）',
                icon: 'fa-cog',
                example: 'デフォルトモデルを gemini-2.5-flash に変更して thinking をオンに'
            },
            ...MINIMAL_SLASH_COMMANDS
        ];
        let slashSuggestionsVisible = false;
        let slashSelectedIndex = 0;
        let lastSlashFilter = null; // last filter the palette was rendered with
        let pendingSlashCommand = null; // 'settings' など。コマンド選択後に残る引数テキストで発動
        const AI_SETTINGS_CONVERSATION_KEY = `ai-settings-conversation:${(typeof CHAT_CONFIG !== 'undefined' && CHAT_CONFIG.currentUsername) || 'anonymous'}`;
        let aiSettingsConversation = [];

        function loadAiSettingsConversation() {
            try {
                const raw = sessionStorage.getItem(AI_SETTINGS_CONVERSATION_KEY);
                const parsed = raw ? JSON.parse(raw) : [];
                if (!Array.isArray(parsed)) return [];
                return parsed.filter((item) => item && (item.role === 'user' || item.role === 'assistant') && typeof item.content === 'string')
                    .slice(-10)
                    .map((item) => ({ role: item.role, content: item.content.slice(0, 1600) }));
            } catch (e) {
                return [];
            }
        }

        function persistAiSettingsConversation() {
            try {
                sessionStorage.setItem(AI_SETTINGS_CONVERSATION_KEY, JSON.stringify(aiSettingsConversation.slice(-10)));
            } catch (e) {
                // Private browsing or storage limits must not block settings use.
            }
        }

        function clearAiSettingsConversation() {
            aiSettingsConversation = [];
            try { sessionStorage.removeItem(AI_SETTINGS_CONVERSATION_KEY); } catch (e) {}
        }

        function appendAiSettingsConversation(role, content) {
            const text = String(content || '').trim();
            if (!text) return;
            aiSettingsConversation.push({ role, content: text.slice(0, 1600) });
            aiSettingsConversation = aiSettingsConversation.slice(-10);
            persistAiSettingsConversation();
        }

        aiSettingsConversation = loadAiSettingsConversation();

        function summarizeAiSettingsConversationValues(values, mode) {
            const entries = Object.entries(values || {});
            const prefix = mode === 'inspect' ? '現在の設定を確認しました。' : '設定を更新しました。';
            const details = entries.map(([key, value]) => `${key}: ${formatAiSettingValue(value).slice(0, 180)}`).join('\n');
            return `${prefix}${details ? `\n${details}` : ''}`.slice(0, 1600);
        }

        // endregion

        // region: Skill suggestions
        // Skill suggestion system (triggered by @ in prompt bar)
        let skillSuggestionsVisible = false;
        let skillSelectedIndex = 0;

        const STS_MODELS = new Set([
            'gpt-transcribe',
            'gpt-live-transcribe',
            'gpt-live-1.2',
            'gpt-live-1.1',
            'gpt-live-1',
            'gpt-realtime-2.1',
            'gpt-realtime-2.1-mini',
            'gpt-realtime-2',
            'gpt-realtime-translate',
            'gpt-realtime-whisper',
            'gpt-realtime-1.5',
            'gpt-realtime',
            'gpt-realtime-mini',
            'gemini-2.5-flash-native-audio-preview-12-2025',
            'gemini-3.1-flash-live-preview',
            'gemini-3.8-live',
            'gemini-3.8-live-extended-thinking',
            'gemini-3.5-live-translate-preview',
            'gemini-3.5-transcribe-live',
            'grok-voice-3.0',
            'grok-voice-think-fast-2.0',
            'grok-voice-latest',
            'grok-voice-think-fast-1.0',
            'grok-voice-fast-1.0',
            'grok-voice-agent',
            'grok-voice-transcribe-2.0',
            'grok-voice-transcribe-2.0-file'
        ]);
        // endregion

        // region: Attachment and model helpers
        const FILE_BASE_URL = CHAT_CONFIG.urls.serveFileBase;
        const FILE_THUMB_BASE_URL = CHAT_CONFIG.urls.serveFileThumbBase;
        const RICH_PASTE_PDF_SERVER_ROUTE = CHAT_CONFIG.urls.richPastePdfServer;
        const IMAGE_EXTS = ['png','jpg','jpeg','webp','gif','bmp','avif','heic','heif'];
        const AUDIO_EXTS = ['mp3','wav','aac','ogg','flac','aiff','aif','m4a','opus','oga','weba','webm'];
        const VIDEO_EXTS = ['mp4','mov','avi','mkv','m4v','webm','mpg','mpeg','wmv','3gp','3gpp','flv'];
        const getFileExt = (name) => {
            const text = typeof name === 'string' ? name : (name == null ? '' : String(name));
            if (!text) return '';
            const idx = text.lastIndexOf('.');
            if (idx === -1) return '';
            return text.slice(idx + 1).toLowerCase();
        };
        const normalizeAttachmentPath = (value) => {
            if (!value) return '';
            let v = '';
            if (typeof value === 'string') {
                v = value;
            } else if (typeof value === 'object') {
                v = String(value.path || value.url || value.name || value.filename || value.filepath || '');
            }
            if (!v) return '';

            try {
                if (v.includes('://')) {
                    v = new URL(v, window.location.origin).pathname || '';
                }
            } catch (e) {}
            if (v.includes('?')) v = v.split('?', 1)[0];
            if (v.includes('#')) v = v.split('#', 1)[0];
            v = v.replace(/^\/+/, '');
            if (v.startsWith('files/')) v = v.slice(6);
            try { v = decodeURIComponent(v); } catch (e) {}
            return v;
        };
        const isGeminiImageModelKey = (model) => {
            const m = (model || '').toLowerCase();
            return m.includes('gemini') && (m.includes('image') || m.includes('nano'));
        };
        const isClaudeModelKey = (model) => {
            const m = (model || '').toLowerCase();
            return m.includes('claude');
        };
        /** API provider for a model (prompt-cache lock key). */
        const getModelApiProvider = (modelId) => {
            const m = String(modelId || '').toLowerCase().trim();
            if (!m) return null;
            if (m.includes('claude')) return 'anthropic';
            if (m.includes('deepseek')) return 'deepseek';
            if (m.startsWith('glm-')) return 'zai';
            if (m.includes('grok') && !m.includes('gpt')) return 'xai';
            if (m.includes('google-tts')) return 'google';
            if (m.includes('gemini') || m.startsWith('veo-') || m.startsWith('lyria-') || m.startsWith('deep-research-') || m.startsWith('antigravity-')) return 'gemini';
            if (m === 'waifu2x' || m === 'realesrgan' || m === 'anime-denoise') return 'local';
            return 'openai';
        };
        const PROVIDER_LABELS = {
            openai: 'OpenAI',
            gemini: 'Gemini',
            anthropic: 'Anthropic (Claude)',
            xai: 'xAI (Grok)',
            deepseek: 'DeepSeek',
            zai: 'Z.AI (GLM)',
            google: 'Google Cloud',
            local: 'Local (On-Device)'
        };
        // endregion

        // region: Prompt cache
        const isPromptCacheEnabled = () => {
            const el = get('enable-prompt-cache');
            return !!(el && el.checked);
        };
        const getPromptCacheLockedProvider = () => {
            if (!isPromptCacheEnabled()) return null;
            const modelEl = get('model-select');
            return getModelApiProvider(modelEl ? modelEl.value : '');
        };
        const getPromptCacheTtlSpec = (model, freeTier = false) => {
            const m = String(model || '').trim().toLowerCase();
            if (!m) return null;
            if (m === 'gpt-5.6' || m.startsWith('gpt-5.6-') || m === 'gpt-6' || m.startsWith('gpt-6.') || m.startsWith('gpt-6-')) {
                return {
                    defaultValue: '30m',
                    options: [
                        { value: '30m', label: '30m (1.25×)' },
                        { value: '12h', label: '12h (2.5×)' }
                    ]
                };
            }
            const oaiExtBases = ['gpt-5.4', 'gpt-5.2', 'gpt-5.1', 'gpt-5.1-codex', 'gpt-5.1-codex-max', 'gpt-5.1-codex-mini', 'gpt-5.1-chat-latest', 'gpt-5', 'gpt-5-codex', 'gpt-4.1'];
            if (oaiExtBases.some(b => m === b || new RegExp(`^${b.replace(/\./g, '\\.')}-\\d{4}-\\d{2}-\\d{2}$`).test(m))) {
                return {
                    defaultValue: '24h',
                    options: [
                        { value: '24h', label: '24h' },
                        { value: 'in_memory', label: 'In-Mem' }
                    ]
                };
            }
            if (m.startsWith('claude-')) {
                return {
                    defaultValue: '5m',
                    options: [
                        { value: '5m', label: '5m (1.25×)' },
                        { value: '1h', label: '1h (2×)' }
                    ]
                };
            }
            if (m.startsWith('kimi-')) {
                return {
                    defaultValue: '5m',
                    options: [
                        { value: '5m', label: '5m (1×)' },
                        { value: '1h', label: '1h (2×)' }
                    ]
                };
            }
            const isGeminiExplicit = (m.startsWith('gemini-3') || m.startsWith('gemini-2.5'))
                && !m.startsWith('gemini-4')
                && !['image', 'tts', 'transcribe', 'live', 'audio', 'embedding', 'nano-banana'].some(tok => m.includes(tok));
            if (isGeminiExplicit && !freeTier) {
                return {
                    defaultValue: 'implicit',
                    options: [
                        { value: 'implicit', label: 'Auto (無料)' },
                        { value: '5m', label: '5m (保管課金)' },
                        { value: '15m', label: '15m (保管課金)' },
                        { value: '1h', label: '1h (保管課金)' }
                    ]
                };
            }
            return null;
        };
        const getSelectedPromptCacheTtl = () => {
            const cacheChk = get('enable-prompt-cache');
            if (!cacheChk || !cacheChk.checked || cacheChk.disabled) return '';
            const modelVal = get('model-select') ? get('model-select').value : '';
            const freeTier = !!(get('enable-gemini-free-tier') && get('enable-gemini-free-tier').checked);
            const spec = getPromptCacheTtlSpec(modelVal, freeTier);
            if (!spec || !spec.options.length) return '';
            const ttlSel = get('prompt-cache-ttl');
            const val = ttlSel ? String(ttlSel.value || '').trim() : '';
            return spec.options.some(o => o.value === val) ? val : spec.defaultValue;
        };
        const updatePromptCacheUi = () => {
            const cacheCont = get('prompt-cache-container');
            const cacheChk = get('enable-prompt-cache');
            const ttlSel = get('prompt-cache-ttl');
            const modelBtn = get('model-selector-btn');
            if (!cacheChk) return;
            const enabled = !!cacheChk.checked;
            if (cacheCont) {
                cacheCont.classList.toggle('ring-1', enabled);
                cacheCont.classList.toggle('ring-teal-500/50', enabled);
                cacheCont.classList.toggle('rounded', enabled);
                cacheCont.classList.toggle('px-1', enabled);
            }
            if (ttlSel) {
                const modelVal = get('model-select') ? get('model-select').value : '';
                const freeTier = !!(get('enable-gemini-free-tier') && get('enable-gemini-free-tier').checked);
                const spec = getPromptCacheTtlSpec(modelVal, freeTier);
                if (spec && spec.options.length) {
                    const prev = String(ttlSel.value || '');
                    const sig = spec.options.map(o => o.value).join(',');
                    if (ttlSel.dataset.optionsSig !== sig) {
                        ttlSel.innerHTML = '';
                        spec.options.forEach(opt => {
                            const o = document.createElement('option');
                            o.value = opt.value;
                            o.textContent = opt.label;
                            ttlSel.appendChild(o);
                        });
                        ttlSel.dataset.optionsSig = sig;
                    }
                    ttlSel.value = spec.options.some(o => o.value === prev) ? prev : spec.defaultValue;
                    ttlSel.disabled = false;
                } else {
                    ttlSel.innerHTML = '';
                    ttlSel.dataset.optionsSig = '';
                    ttlSel.disabled = true;
                }
            }
            if (modelBtn) {
                if (enabled) {
                    modelBtn.title = 'PromptCache有効: 同一APIプロバイダのモデルのみ選択可能';
                    modelBtn.classList.add('border-teal-500/60');
                } else {
                    modelBtn.title = '';
                    modelBtn.classList.remove('border-teal-500/60');
                }
            }
        };
        const clearPromptCache = async (restoreOnFailure = false) => {
            const cacheChk = get('enable-prompt-cache');
            const wasOn = restoreOnFailure || !!(cacheChk && cacheChk.checked);
            if (cacheChk) cacheChk.checked = false;
            if (typeof window.markPromptCacheAutoSuppressed === 'function') window.markPromptCacheAutoSuppressed();
            updatePromptCacheUi();
            if (typeof currentThreadId !== 'undefined' && currentThreadId) {
                try {
                    const response = await apiFetch('/api/threads/' + encodeURIComponent(currentThreadId) + '/settings', {
                        method: 'PUT',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ enable_prompt_caching: false })
                    });
                    if (!response.ok) throw new Error('failed');
                } catch (e) {
                    if (wasOn && cacheChk) {
                        cacheChk.checked = true;
                        updatePromptCacheUi();
                    }
                    showToast('プロンプトキャッシュを解除できませんでした', 'error', true);
                    return;
                }
            }
            showToast('プロンプトキャッシュを解除しました。', 'info', true);
        };
        const bindPromptCacheControls = () => {
            const cacheChk = get('enable-prompt-cache');
            if (cacheChk && cacheChk.dataset.bound !== '1') {
                cacheChk.dataset.bound = '1';
                cacheChk.addEventListener('change', () => {
                    updatePromptCacheUi();
                    if (cacheChk.checked) {
                        if (typeof window.clearPromptCacheAutoSuppressed === 'function') window.clearPromptCacheAutoSuppressed();
                        const prov = getModelApiProvider(get('model-select') ? get('model-select').value : '');
                        const label = PROVIDER_LABELS[prov] || prov || '現在のAPI';
                        showToast(`PromptCache を有効化しました。以降は ${label} 以外のモデルに変更できません。`, 'info', true);
                    } else {
                        clearPromptCache(true);
                    }
                });
            }
            const clearBtn = get('clear-prompt-cache-btn');
            if (clearBtn && clearBtn.dataset.bound !== '1') {
                clearBtn.dataset.bound = '1';
                clearBtn.addEventListener('click', () => { clearPromptCache(); });
            }
        };
        // endregion

        // region: Media support helpers
        const getModelMediaSupport = (model) => {
            const m = (model || '').toLowerCase();
            if (!m.includes('gemini')) return { audio: false, video: false };
            if (m === 'gemini-nano-banana-3' || m === 'gemini-nano-banana-2.1') return { audio: false, video: true };
            if (m.includes('image') || m.includes('nano') || m.includes('tts') || m.includes('native-audio') || m.includes('live')) {
                return { audio: false, video: false };
            }
            if (m.includes('embedding') || m.startsWith('veo-') || m.includes('omni-flash') || m.includes('omni-1.1-flash') || m.startsWith('lyria-')) {
                return { audio: false, video: false };
            }
            return { audio: true, video: true };
        };
        const supportsAudioInputModel = () => getModelMediaSupport(get('model-select').value).audio;
        const isImagePath = (path) => IMAGE_EXTS.includes(getFileExt(path || ''));
        const isAudioPath = (path) => AUDIO_EXTS.includes(getFileExt(path || ''));
        const isVideoPath = (path) => VIDEO_EXTS.includes(getFileExt(path || ''));
        // endregion

        // region: Voice lists and model type predicates
        const OPENAI_TTS_VOICES = ['alloy','ash','ballad','coral','echo','fable','nova','onyx','sage','shimmer','verse','marin','cedar'];
        const GEMINI_TTS_VOICES = [
            'Zephyr','Puck','Charon','Kore','Fenrir','Leda','Orus','Aoede','Callirrhoe','Autonoe',
            'Enceladus','Iapetus','Umbriel','Algieba','Despina','Erinome','Algenib','Rasalgethi','Laomedeia','Achernar',
            'Alnilam','Schedar','Gacrux','Pulcherrima','Achird','Zubenelgenubi','Vindemiatrix','Sadachbia','Sadaltager','Sulafat'
        ];
        const OPENAI_STS_VOICES = ['alloy','ash','ballad','coral','echo','sage','shimmer','verse','marin','cedar'];
        // GPT-Live adds regional voices to the standard set (default: marin).
        const OPENAI_LIVE_VOICES = [...OPENAI_STS_VOICES,
            'pearl','quartz','ripple','halo','vesper','willow','stone','gleam','meridian','bossa','tempo','beacon','delta','cinder',
            'calandria','compas','hornero','luciernaga','destello','nuri','juni','flitz','brise','sillage','nira','harema','shida','noeul',
            'tanyang','bailin','senda','lino','yaz','orkun','sandeul','aabha','yomna','nader'];
        const OPENAI_LIVE_STS_MODELS = new Set(['gpt-live-1', 'gpt-live-1.1', 'gpt-live-1.2']);
        const OPENAI_LIVE_EAGERNESS_MODELS = new Set(['gpt-live-1.1', 'gpt-live-1.2']);
        const OPENAI_REASONING_STS_MODELS = new Set(['gpt-realtime-2', 'gpt-realtime-2.1', 'gpt-realtime-2.1-mini']);
        const GEMINI_INTERACTIONS_TTS_MODELS = new Set(['gemini-3.8-flash-tts', 'gemini-3.8-flash-lite-tts']);
        const GROK_STS_VOICES = ['Ara','Rex','Sal','Eve','Leo'];
        const GROK_TTS_VOICES = ['Eve','Ara','Rex','Sal','Leo'];
        const GEMINI_STS_VOICES = [
            'Zephyr','Puck','Charon','Kore','Fenrir','Leda','Orus','Aoede','Callirrhoe','Autonoe',
            'Enceladus','Iapetus','Umbriel','Algieba','Despina','Erinome','Algenib','Rasalgethi','Laomedeia','Achernar',
            'Alnilam','Schedar','Gacrux','Pulcherrima','Achird','Zubenelgenubi','Vindemiatrix','Sadachbia','Sadaltager','Sulafat'
        ];
        const GROK_PCM_RATES = [8000,16000,22050,24000,32000,44100,48000];
        const isTtsModel = () => get('model-select').value.includes('tts');
        const isGptImageModel = () => (get('model-select').value || '').includes('gpt-image');
        const isGeminiImageModel = () => isGeminiImageModelKey(get('model-select').value);
        const isMistralOcrModel = (model) => {
            const m = String(model != null ? model : ((get('model-select') && get('model-select').value) || '')).toLowerCase();
            return m === 'mistral-ocr-4-0' || m === 'mistral-ocr-latest' || m.startsWith('mistral-ocr');
        };
        const _sarKey = (m) => String(m != null ? m : ((get('model-select') && get('model-select').value) || '')).toLowerCase().trim();
        const isSarashinaModelKey = (m) => _sarKey(m).startsWith('sarashina');
        const isSarashinaThinkingModel = (m) => ['sarashina3.2-mini-thinking', 'sarashina3.2v-nano-thinking'].includes(_sarKey(m));
        const isSarashinaNonChatModel = (m) => ['sarashina3-embedding', 'sarashina3-rerank', 'sarashina3.2-translate', 'sarashina3.2-asr', 'sarashina3.2-tts'].includes(_sarKey(m));
        const updateSarashinaTaskUi = (model) => {
            const w = get('sarashina-task-options'), k = _sarKey(model);
            if (!w) return;
            const flags = { 'sarashina-emb-wrap': k === 'sarashina3-embedding', 'sarashina-rerank-wrap': k === 'sarashina3-rerank', 'sarashina-translate-wrap': k === 'sarashina3.2-translate' };
            w.classList.toggle('hidden', !Object.values(flags).some(Boolean));
            Object.entries(flags).forEach(([id, on]) => { const el = get(id); if (el) el.classList.toggle('hidden', !on); });
            const iw = get('sarashina-rerank-inst-wrap'), tt = get('sarashina-rerank-task-type');
            if (iw && tt) iw.classList.toggle('hidden', k !== 'sarashina3-rerank' || tt.value !== 'CUSTOMIZE');
        };
        const applySarashinaToggleOptions = (model, ml, c) => {
            if (!isSarashinaModelKey(model)) return;
            [c.searchChk, c.pyChk].forEach(e => { if (e) { e.checked = false; e.disabled = true; } });
            [c.searchCont, c.pyCont].forEach(e => { if (e) e.classList.add('opacity-50', 'pointer-events-none'); });
            if (isSarashinaThinkingModel(model)) {
                c.setMode('effort');
                if (c.thinkOpts) c.thinkOpts.classList.remove('hidden');
                if (c.thinkChk) { c.thinkChk.checked = true; c.thinkChk.disabled = true; }
            } else {
                if (c.thinkOpts) c.thinkOpts.classList.add('hidden');
                if (c.reasonOpts) c.reasonOpts.classList.add('hidden');
            }
            if ((isSarashinaNonChatModel(model) || ml === 'sarashina3-guard') && c.sysChk && c.sysLbl) {
                c.sysChk.checked = false; c.sysChk.disabled = true; c.sysLbl.classList.add('opacity-50');
            }
            if (c.vmi) c.vmi.classList.toggle('hidden', ml !== 'sarashina3.2-mini-thinking' && ml !== 'sarashina3-nano');
        };
        const collectSarashinaPayload = () => {
            const k = _sarKey(), out = {}, p = 'sarashina';
            [['3-embedding','_embedding_task_type','-emb-task-type'],
             ['3-rerank','_rerank_task_type','-rerank-task-type'],
             ['3-rerank','_rerank_instruction','-rerank-instruction'],
             ['3-rerank','_rerank_documents','-rerank-documents'],
             ['3.2-translate','_translate_source','-translate-source'],
             ['3.2-translate','_translate_target','-translate-target'],
             ['3.2-translate','_translate_style','-translate-style'],
             ['3.2-tts','_tts_format','-tts-format'],
             ['3.2-tts','_tts_seed','-tts-seed'],
             ['3.2-asr','_asr_response_format','-asr-format'],
             ['3.2-asr','_asr_keywords','-asr-keywords'],
             ['3.2-asr','_asr_biasing_threshold','-asr-threshold']].forEach(([m, f, id]) => {
                const el = get(p + id); out[p + f] = k === p + m && el ? el.value : null;
            });
            return out;
        };
        const isLlmModel = () => {
            const m = (get('model-select').value || '').toLowerCase();
            if (isMistralOcrModel(m)) return false;
            if (isIdeogramModelKey(m)) return false;
            if (isWaifu2xModelKey(m) || isRealEsrganModelKey(m)) return false;
            if (isSarashinaNonChatModel(m)) return false;
            if (
                m.includes('tts') ||
                m.includes('transcribe') ||
                m.includes('realtime') ||
                m.includes('voice-agent') ||
                m.includes('native-audio') ||
                m.includes('live') ||
                m.includes('image') ||
                m.includes('video') ||
                isGeminiVideoModelKey(m) ||
                isGeminiMusicModelKey(m) ||
                isGeminiEmbeddingModelKey(m)
            ) return false;
            if (m.includes('gemini') && (m.includes('image') || m.includes('nano'))) return false;
            return m.includes('gpt') || m.includes('gemini') || m.includes('grok') || m.includes('deepseek') || m.startsWith('glm-') || m.startsWith('deep-research-') || m.startsWith('antigravity-');
        };
        const isGrokImageModel = () => {
            const m = (get('model-select').value || '').toLowerCase();
            return m.includes('grok') && (m.includes('imagine') || m.includes('image')) && !m.includes('video');
        };
        const isImageGenerationModel = (model) => {
            const m = String(model != null ? model : (get('model-select') ? get('model-select').value : '')).toLowerCase();
            if (!m) return false;
            if (m.includes('grok') && (m.includes('imagine') || m.includes('image')) && !m.includes('video')) return true;
            if (m.includes('gpt-image') || m.includes('imagen')) return true;
            if (m.startsWith('ideogram-')) return true;
            if (m.includes('gemini') && (m.includes('image') || m.includes('nano'))) return true;
            return false;
        };
        const isIdeogramModelKey = (model) => String(model || '').toLowerCase().startsWith('ideogram-');
        const isIdeogramModel = (model) => isIdeogramModelKey(model != null ? model : get('model-select').value);
        const isWaifu2xModelKey = (model) => String(model || '').toLowerCase().trim() === 'waifu2x';
        const isWaifu2xModel = (model) => isWaifu2xModelKey(model != null ? model : (get('model-select') ? get('model-select').value : ''));
        const isRealEsrganModelKey = (model) => String(model || '').toLowerCase().trim() === 'realesrgan';
        const isRealEsrganModel = (model) => isRealEsrganModelKey(model != null ? model : (get('model-select') ? get('model-select').value : ''));
        const isLocalUpscalerModel = (model) => isWaifu2xModel(model) || isRealEsrganModel(model);
        function getRealEsrganOptions() {
            const model = get('realesrgan-model') ? get('realesrgan-model').value : 'realesr-general-x4v3';
            const outscale = get('realesrgan-outscale') ? get('realesrgan-outscale').value : 'auto';
            const rawDenoise = Number(get('realesrgan-denoise') ? get('realesrgan-denoise').value : 1.0);
            const denoise = Number.isFinite(rawDenoise) ? Math.max(0, Math.min(1, rawDenoise)) : 1.0;
            return { model, outscale, denoise };
        }
        function getWaifu2xOptions() {
            const arch = get('waifu2x-arch') ? get('waifu2x-arch').value : 'swin_unet';
            let style = get('waifu2x-style') ? get('waifu2x-style').value : 'art';
            let scale = Number(get('waifu2x-scale') ? get('waifu2x-scale').value : 2);
            let noise = Number(get('waifu2x-noise') ? get('waifu2x-noise').value : 1);
            if (arch === 'cunet') {
                style = 'art';
                if (scale === 4) scale = 2;
            }
            if (scale === 1 && noise < 0) noise = 1;
            return { arch, style, scale, noise };
        }
        const isNanoBanana3Model = (model) => String(model || (get('model-select') && get('model-select').value) || '').toLowerCase() === 'gemini-nano-banana-3';
        const isGeminiImageSearchModel = (model) => {
            const m = String(model || (get('model-select') && get('model-select').value) || '').toLowerCase();
            return m === 'gemini-nano-banana-3' || m === 'gemini-nano-banana-2.1'
                || (m.includes('gemini-3.1-flash-image') && !m.includes('gemini-3.1-flash-lite-image'));
        };
        const isNanoBanana3Upscale = (model) => isNanoBanana3Model(model)
            && get('gemini-image-task')?.value === 'upscale';
        const isNanoBanana3MaskEnabled = (model) => isNanoBanana3Model(model)
            && (!get('gemini-image-task') || get('gemini-image-task').value === 'auto');
        const isIdeogramBackgroundRemoval = (model) => isIdeogramModel(model)
            && get('ideogram-image-operation')?.value === 'remove_background';
        const isIdeogramObjectRemoval = (model) => isIdeogramModel(model)
            && get('ideogram-image-operation')?.value === 'remove_object';
        const ideogramPromptForSend = (draft) => isIdeogramBackgroundRemoval() ? '背景を削除'
            : isIdeogramObjectRemoval() ? 'オブジェクトを削除'
            : isNanoBanana3Upscale() ? '画像をアップスケール' : draft;
        let ideogramDisabledDraft = null;
        function updateIdeogramPromptInputUi() {
            const input = get('prompt-input');
            if (!input) return;
            const noPromptAction = isIdeogramBackgroundRemoval() || isIdeogramObjectRemoval() || isNanoBanana3Upscale();
            if (noPromptAction && ideogramDisabledDraft === null) {
                ideogramDisabledDraft = { value: input.value, placeholder: input.placeholder };
                input.value = '';
            } else if (!noPromptAction && ideogramDisabledDraft !== null) {
                input.value = ideogramDisabledDraft.value;
                input.placeholder = ideogramDisabledDraft.placeholder;
                ideogramDisabledDraft = null;
            }
            input.disabled = noPromptAction;
            input.classList.toggle('opacity-50', noPromptAction);
            if (noPromptAction) input.placeholder = isIdeogramObjectRemoval()
                ? 'Object Remover は画像とマスクが必要です。送信ボタンで実行'
                : isNanoBanana3Upscale()
                    ? 'Direct Upsampling は指示文不要です（1〜14枚の画像を添付して送信）'
                    : '背景削除は指示文不要です。送信ボタンで実行';
        }
        const IDEOGRAM_IMAGE_FIELDS = ['operation', 'count', 'aspect', 'resolution', 'quality', 'speed', 'magic', 'style', 'negative', 'seed'];
        const ideogramModelTraits = (model) => {
            const m = String(model || '').toLowerCase();
            const isV46 = m === 'ideogram-4.6';
            const isEditModel = isV46 || m === 'ideogram-4.5';
            return {
                edit: isEditModel,
                quality: isEditModel,
                speed: !isEditModel,
                resolution: isEditModel || m === 'ideogram-4.0',
                resolution4k: isV46,
                style: m === 'ideogram-3.0' || m === 'ideogram-2a' || m === 'ideogram-2.0',
                negative: m === 'ideogram-3.0' || m === 'ideogram-2.0',
                styleOptions: m === 'ideogram-3.0'
                    ? ['auto', 'general', 'realistic', 'design', 'fiction', 'stylized']
                    : ['auto', 'general', 'realistic', 'design', 'render_3d', 'anime']
            };
        };
        const isGrokVideoModel = () => {
            const m = (get('model-select').value || '').toLowerCase();
            return m.includes('grok') && m.includes('video');
        };
        const isGeminiVideoModelKey = (model) => {
            const m = (model || '').toLowerCase();
            return m.startsWith('veo-') || m.includes('omni-flash') || m.includes('omni-1.1-flash');
        };
        const isGeminiVideoModel = () => isGeminiVideoModelKey(get('model-select').value);
        const isGeminiMusicModelKey = (model) => {
            const m = (model || '').toLowerCase();
            return m.startsWith('lyria-');
        };
        const isGeminiMusicModel = () => isGeminiMusicModelKey(get('model-select').value);
        const isGeminiEmbeddingModelKey = (model) => {
            const m = (model || '').toLowerCase();
            return m.includes('gemini-embedding');
        };
        const isGeminiEmbeddingModel = () => isGeminiEmbeddingModelKey(get('model-select').value);

        const isStsModel = () => STS_MODELS.has(get('model-select').value);
        const isTranscriptionModel = () => {
            const model = get('model-select') ? get('model-select').value : '';
            return model === 'gpt-transcribe' || model === 'gpt-live-transcribe' || model === 'gpt-realtime-whisper' || model === 'grok-voice-transcribe-2.0-file';
        };
        const isGeminiLiveModel = () => {
            const m = get('model-select').value;
            return m === 'gemini-2.5-flash-native-audio-preview-12-2025' || m === 'gemini-3.1-flash-live-preview' || m === 'gemini-3.8-live' || m === 'gemini-3.8-live-extended-thinking' || m === 'gemini-3.5-live-translate-preview' || m === 'gemini-3.5-transcribe-live';
        };
        const isGeminiLiveTranslateModel = () => get('model-select').value === 'gemini-3.5-live-translate-preview';
        const isGeminiLiveTranscribeModel = () => get('model-select').value === 'gemini-3.5-transcribe-live';
        // Live API documents these canonical BCP-47 codes; the panel offers
        // the shorter zh-CN / zh-TW / pt labels.
        const GEMINI_TARGET_LANG_ALIASES = {
            'zh': 'zh-Hans', 'zh-cn': 'zh-Hans', 'zh-hans': 'zh-Hans',
            'zh-tw': 'zh-Hant', 'zh-hant': 'zh-Hant',
            'pt': 'pt-BR', 'pt-br': 'pt-BR', 'pt-pt': 'pt-PT'
        };
        const normalizeGeminiTargetLang = (value) => {
            const key = String(value || 'ja').trim().toLowerCase();
            if (GEMINI_TARGET_LANG_ALIASES[key]) return GEMINI_TARGET_LANG_ALIASES[key];
            return key.split('-')[0].split('_')[0] || 'ja';
        };
        const isGeminiLiveThinkingModel = () => {
            const m = get('model-select').value;
            return m === 'gemini-3.1-flash-live-preview' || m === 'gemini-3.8-live-extended-thinking';
        };
        const isXaiLiveTranscribeModel = () => !!get('model-select') && get('model-select').value === 'grok-voice-transcribe-2.0';
        const isGeminiRealtimeMusicModel = () => (get('model-select').value || '') === 'lyria-realtime-exp';
        const isLyriaRealtimeModel = () => isGeminiRealtimeMusicModel();
        // True real-time STS models: OpenAI Realtime conversation models and
        // Grok Voice use the server-held session. Gemini Live models first try
        // a browser-direct WebSocket with a one-use ephemeral token (lower
        // latency) and fall back to the server session for Vertex AI or when
        // token provisioning fails.
        const isRealtimeSessionModel = () => {
            if (!isStsModel()) return false;
            if (isTranscriptionModel()) return false;
            if (get('model-select') && get('model-select').value === 'gpt-realtime-whisper') return false;
            return true;
        };
        const getStsProvider = (model) => {
            const m = (model || '').toLowerCase();
            if (m.includes('gpt-realtime') || OPENAI_LIVE_STS_MODELS.has(m) || m === 'gpt-transcribe' || m === 'gpt-live-transcribe') return 'openai';
            if (m.includes('grok-voice')) return 'xai';
            if (m.includes('gemini') && (m.includes('native-audio') || m.includes('live'))) return 'gemini';
            return null;
        };
        const supportsLiveTextInput = (modelArg) => {
            const m = String(modelArg != null ? modelArg : ((get('model-select') && get('model-select').value) || '')).trim();
            if (!m || !STS_MODELS.has(m)) return false;
            if (m === 'gpt-realtime-translate' || m === 'gemini-3.5-live-translate-preview') return false;
            if (m === 'gemini-3.5-transcribe-live' || m === 'grok-voice-transcribe-2.0') return false;
            if (m === 'gpt-transcribe' || m === 'gpt-live-transcribe' || m === 'gpt-realtime-whisper' || m === 'grok-voice-transcribe-2.0-file') return false;
            return true;
        };
        const getAudioUiMode = (modelArg) => {
            const m = String(modelArg != null ? modelArg : ((get('model-select') && get('model-select').value) || '')).trim();
            if (!m) return 'none';
            if (STS_MODELS.has(m)) return supportsLiveTextInput(m) ? 'live-hybrid' : 'voice-only';
            if (m.toLowerCase().includes('tts')) return 'tts';
            if (m.toLowerCase() === 'sarashina3.2-asr') return 'asr';
            if (m === 'lyria-realtime-exp') return 'lyria-realtime';
            if (m === 'lyria-3.5' || m === 'lyria-3-pro-preview' || m === 'lyria-3-clip-preview') return 'lyria';
            return 'none';
        };
        // endregion

        // region: STS and TTS UI
        function setStsStatus(text, recording = false) {
            const s = get('sts-status');
            const voStatus = get('voice-only-status');
            const b = get('sts-mic-btn');
            const micBtn = get('mic-btn');
            const liveBar = get('audio-live-status-bar');
            const cancelBtn = get('sts-cancel-btn');
            const stopBtn = get('sts-stop-btn');
            const muteBtn = get('sts-mute-btn');
            const voCancel = get('voice-only-cancel-btn');
            const mode = getAudioUiMode();
            if (s && text) s.innerText = text;
            if (voStatus && text) voStatus.innerText = text;
            if (b) {
                if (recording) {
                    b.classList.add('bg-red-600', 'animate-pulse');
                    b.classList.remove('bg-cyan-600');
                } else {
                    b.classList.remove('bg-red-600', 'animate-pulse');
                    b.classList.add('bg-cyan-600');
                }
            }
            if (micBtn && mode === 'live-hybrid') {
                micBtn.classList.toggle('is-live-active', !!recording);
                if (!recording) {
                    micBtn.classList.remove('bg-red-600', 'animate-pulse');
                    micBtn.classList.add('bg-gray-700');
                }
            }
            if (liveBar) {
                const showLiveBar = (mode === 'live-hybrid' || mode === 'voice-only') && (recording || (text && text !== 'Tap to speak' && text !== 'マイクをタップして開始'));
                liveBar.classList.toggle('hidden', !showLiveBar);
            }
            if (muteBtn) muteBtn.classList.toggle('hidden', !recording || mode !== 'live-hybrid');
            if (cancelBtn) cancelBtn.classList.toggle('hidden', !recording);
            if (stopBtn) stopBtn.classList.toggle('hidden', !recording || mode !== 'live-hybrid');
            if (voCancel) voCancel.classList.toggle('hidden', !recording);
        }
        function updateStsUi() {
            const model = get('model-select') ? get('model-select').value : '';
            const mode = getAudioUiMode(model);
            const inputRow = get('input-row');
            const promptInput = get('prompt-input');
            const micBtn = get('mic-btn');
            const audioWrap = get('audio-composer-wrap');
            const lyriaControls = get('lyria-inline-controls');
            const liveStatusBar = get('audio-live-status-bar');
            const modeClasses = ['composer-mode-live-hybrid', 'composer-mode-voice-only', 'composer-mode-tts', 'composer-mode-asr', 'composer-mode-lyria', 'composer-mode-lyria-realtime'];
            if (inputRow) {
                inputRow.classList.remove('hidden', ...modeClasses);
                if (mode !== 'none') inputRow.classList.add(`composer-mode-${mode}`);
            }
            if (audioWrap) audioWrap.classList.toggle('hidden', mode === 'none');
            if (lyriaControls) lyriaControls.classList.toggle('hidden', mode !== 'lyria-realtime');
            if (liveStatusBar && mode !== 'live-hybrid' && mode !== 'voice-only') {
                liveStatusBar.classList.add('hidden');
            }
            const sections = {
                'audio-settings-section-sts': mode === 'live-hybrid' || mode === 'voice-only',
                'audio-settings-section-tts': mode === 'tts',
                'audio-settings-section-asr': mode === 'asr',
                'audio-settings-section-lyria': mode === 'lyria',
                'audio-settings-section-lyria-realtime': mode === 'lyria-realtime'
            };
            Object.entries(sections).forEach(([id, on]) => {
                const el = get(id);
                if (el) el.classList.toggle('hidden', !on);
            });
            const popTitle = get('audio-settings-popover-title');
            if (popTitle) {
                const titles = {
                    'live-hybrid': 'ライブ音声設定',
                    'voice-only': isGeminiLiveTranslateModel() || model === 'gpt-realtime-translate' ? 'リアルタイム翻訳設定' : '音声文字起こし設定',
                    'tts': '音声合成 (TTS) 設定',
                    'asr': '音声文字起こし (ASR) 設定',
                    'lyria': '音楽生成設定',
                    'lyria-realtime': 'Lyria RealTime 音楽設定'
                };
                popTitle.textContent = titles[mode] || '音声設定';
            }
            if (promptInput) {
                if (mode === 'live-hybrid') {
                    promptInput.placeholder = 'テキストを入力、またはマイクでライブ会話...';
                } else if (mode === 'tts') {
                    promptInput.placeholder = '読み上げるテキストを入力...';
                } else if (mode === 'asr' || model === 'gemini-3.5-transcribe') {
                    promptInput.placeholder = '音声ファイルを添付（任意で補足指示を入力）...';
                } else if (mode === 'lyria-realtime') {
                    promptInput.placeholder = '音楽プロンプトを入力して送信（再生中もリアルタイム変更）...';
                } else {
                    promptInput.placeholder = enterToSend ? 'Enter で送信 (Shift+Enterで改行)...' : 'Ctrl + Enter で送信...';
                }
            }
            if (micBtn) {
                micBtn.title = mode === 'live-hybrid' ? 'ライブ音声会話を開始/停止' : 'Voice Input';
                if (mode !== 'live-hybrid') micBtn.classList.remove('is-live-active');
            }
            if (mode === 'voice-only') {
                if (window.setPromptExpanded) window.setPromptExpanded(false);
                setStsStatus('マイクをタップして開始', false);
            } else if (mode === 'live-hybrid') {
                setStsStatus('Tap to speak', false);
            }
            if (window.AudioSettingsPopover) window.AudioSettingsPopover.syncModel(mode);
            if (window.VoiceStudio && window.VoiceStudio.syncDock) window.VoiceStudio.syncDock();
        }
