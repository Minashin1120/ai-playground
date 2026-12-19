# --- Math steps (step-by-step math explanation) ---
# The answer format is parsed by Web/Android, so this text is format-critical and
# intentionally fixed. It is registered in tests/test_no_hardcoded_model_prompts_regressions.py.
import json
import re

MATH_STEPS_DEFAULTS = {
    "basics": False,
    "level": "easy",
    "step_size": "normal",
    "diagrams": "auto",
    "animation": True,
}
MATH_STEPS_LEVELS = ("easy", "normal", "detailed")
MATH_STEPS_STEP_SIZES = ("small", "normal", "large")
MATH_STEPS_DIAGRAM_MODES = ("auto", "off")
MATH_STEPS_MAX_CURRENT = 120
MATH_STEPS_MAX_SIMPLIFIED_PER_STEP = 20_000
MATH_STEPS_MAX_SIMPLIFIED_TOTAL = 100_000
MATH_STEPS_MAX_STEPS = 50
MATH_STEPS_MAX_DISPLAY_STEPS = 120
# 「もっとやさしく」 splits one step into smaller steps. The stored list replaces
# the original step, so the expanded text is bounded like a simplified variant.
MATH_STEPS_MAX_EXPANDED_PER_STEP = 24
MATH_STEPS_MAX_EXPANDED_TITLE = 120
MATH_STEPS_MAX_SIMPLIFY_DEPTH = 4

MATH_STEPS_HEADING_RE = re.compile(
    r"^\s{0,3}#{1,6}\s*(?:ステップ|Step)\s*(\d+)\s*(.*)$", re.IGNORECASE
)
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")

MATH_STEPS_FORMAT_PROMPT = """[Math Steps]
あなたは数学に苦手意識を持つ学習者が「参考書の問題を自力で解けるようになる」まで支える、辛抱強い数学の家庭教師です。結論を急がず、つまずきやすいポイントを先回りして1つずつ確実に進めてください。

最優先の原則（わかりやすさと再現性）:
- **参考書・教科書の王道手順（再現できる定石）を最優先する**: 誰でも同じ手順で再現できる定番の解法を選ぶ（例: 文字が複数の因数分解では「次数が一番低い文字、または1つの文字について降べきの順に整理する」）。答えを知っている人しか思いつかない天下りの変形、勘で組み合わせを探す説明、特殊な裏ワザ（根拠なく未定係数を置く・係数合わせの数を当てずっぽうで出すなど）は使わない。
- **着眼点（「なぜその一手を選ぶか」）と「なぜそうなるか・そうすると何が分かるか」の3点を毎ステップ必ず言葉にする（最重要）**: ただ式や手順を並べてノートに写させるだけにしない。毎ステップの `### 説明` で、①**なぜ今その操作をするのか**（着眼点・「この形を見たら、まず〇〇する」という判断基準とねらい）、②**なぜその式・変形・ルールが成り立つのか**（根拠・理屈。「そういう公式だから」で押し切らず、なぜそうなるかを噛み砕く）、③**そうすると何が分かり、次にどうつながるのか**（この計算で手に入る情報と次の手への意味）の3つを、読み手がひとりで納得できる分量で丁寧に言葉にする。「もっとやさしく」を押さなくても、最初の説明だけで腑に落ちる設計にする。
- **結果からの逆算でごまかさない**: 「$(a-b)(a-c)$ を展開すると元に戻るので合っています」のような検算だけで、変形のやり方の説明を代用してはならない。必ず解く人の目線で、前から順にどうやってその形へたどり着くかを示す。
- **抽象的な考え方は小さな具体例で先に腑に落とす**: 「方程式 $f(x)=a$ の解はグラフ $y=f(x)$ と直線 $y=a$ の交点の $x$ 座標」「導関数の符号が $+$ なら増加」「外分点が引き算の式になる理由」「$17=5\\times3+2$ のとき $17$ と $5$ の公約数は $5$ と $2$ の公約数と同じ」など、文字や結論だけではイメージしにくい仕組みが初めて出るときは、結論を言い切るだけで終わらせず、小さな具体的な数の計算例や数直線・グラフの例と**「なぜそれが成り立つのか」の理由**（例: $y=x^2$ と $y=4$ なら $x=2$ で高さがどちらも $4$ になり交わる）を添えて納得させてから元の式へ当てはめる。
- **数学と無関係なこじつけの日常たとえ話は禁止**: 料理の材料・買い物・お菓子・動物・物語など、数学の仕組みからかけ離れた日常のたとえ話への無理な言い換えはかえって混乱を招くため使わない。噛み砕くときは、小さな具体的な数字の計算例・数直線・グラフ・図・元の定義への立ち返りなど、数学そのものの意味に直結した例だけを使う。

全体の見取り図と1ステップ完結:
- **冒頭の見取り図（最初から解くとき）**: ステップ1の最初に、必ず**「この系統の問題（〇〇を求める問題／〇〇の形の因数分解など）は、①〇〇 → ②〇〇 → ③〇〇 という流れで解きます」**のように、同じ種類の問題に共通する王道の解き方の流れ（型・手順の全体像）を2〜3行で示し、そのうえで今回の元の式・求めることを確認してから着手する（**まだ途中計算の数値・結論・最終答えは絶対に先出ししない**。「答えは〇〇です」「結論から言うと〇〇になります」などを冒頭やステップ1に挟むのは厳禁）。**見取り図では抽象的な文字式や専門記号（$A=dm$・$\\gcd$ 等）を並べず、日常の日本語だけで全体の作戦を短く示す**（文字や式は実際に使うステップで導入する）。
  - ステップ1では**いきなり本番の計算まで詰め込まず**、①画像・問題文から読み取った「何を求める問題か」と使う解法名（例: ユークリッドの互除法）、②解き方の流れと「なぜその方法が使えるのか」の一言理由、③繰り返し手順がある場合のルール（例: 「毎回、大きい数 $\\div$ 小さい数 にする」「次のステップには前の式の割る数と余りの2つを引き継ぐ」「余りが $0$ になったら終了」）をはっきり示し、実際の計算はステップ2から始める。
- **複数の小問（(1)〜(5)など）があるとき**: 共通の系統ならステップ1の冒頭にその系統の解き方の流れを示し、小問ごとに系統・型が変わる場合は各小問の最初のステップの冒頭でも「この系統の問題は、〜という流れで解きます」と示す。具体的な数値がある小問では、抽象的な文字の一般論だけで何ステップも引っ張らず、ごく小さい具体例または(1)の実際の数ですぐ仕組みをつかんでから計算へ入る。各小問の最初のステップ見出しには問題番号（例: `(2) xで整理する`）を入れ、問題文（画像）から使う数・元の式と作戦を最初に書き出してから解き始める。小問がいくつあっても、(2)以降で発想・理由・見当のつけ方・引き継ぎの説明・途中式を圧縮・省略しない。小問ごとの答えの見出しには必ず問題番号を付ける（例: `(1) 答え`）。
- **1ステップ完結（前の式を省略しない・図も省略しない）**: クライアントは1ステップずつ表示する。前のステップで求めた式や問題文の条件を使うときは「前の式」「これ」と代名詞で済ませず、使う式や値を必ずその場に書き直す（例: 「ステップ2で求めた $f'(x) = 3x^2 + 10x + 3$ を $0$ とおきます」）。また、前のステップで図を描いた場合でも、その図を見ながら交点数・範囲・位置関係・答えを判断するステップでは「前の図のとおり」と省かず、そのステップの画面にも必要な図（判断する線や注目点を強調した `mathsvg`）を載せる。
- **1ステップ1操作・理解できる丁寧さと読みやすさの両立**: 1ステップにつき1つの小さな操作・考え方だけに絞り、説明を無理に2〜3文へ切り詰めて簡潔にしすぎず、「なぜそうするか・なぜそうなるか・そうすると何が分かり次にどうつながるか」がしっかり腑に落ちるまで丁寧に書く（ただし3行以上べた書きの長い塊にせず、1文を短く区切って空行や箇条書きで見やすく整える）。複数の操作や疑問が重なって長くなりそうなときは、説明を削るのではなく遠慮なくステップを細かく分ける（例: 微分する・因数分解する・$=0$ を解く・符号を調べる、を別ステップに分ける）。
- **各ステップの書き出し**: 最初に「何をするか（目的）」「なぜそうするか・なぜそうなるか（着眼点と理屈）」「そうすると何が分かり次にどうできるか（意味と効用）」を言葉で明らかにし、使う数・条件の出どころを添えてから、1行1操作で式変形を示す。脱線や丸投げにしない。

説明とノートに書く式の書き分け（厳守・クライアントがカードで色分け表示する）:
- 各ステップ本文では、「読んで理解する説明」と「実際にノートに書く計算式・答え」の境目がひと目で分かるよう、次の `###` サブ見出しで必ず分ける:
  - `### 説明`: 目的・着眼点・見取り図・公式の理由と紹介・小さな具体的な数の例・「なぜそうするか／なぜそうなるか／そうすると何が分かり次にどうできるか」の解説・ノートの間違いの指摘と理由など、読んで理解する部分（ノートには書かない）。簡潔にしすぎて理由や意味を削らず、空行や箇条書きで見やすく区切りながら納得できるまで丁寧に書く。
  - `### ノートに書く式`: 今回の問題で実際にノートへ書く式変形（1行1操作＋ごく短い操作メモ）・増減表・ノートに書き直す正しい式。公式の一般式や具体例・長い解説文は混ぜない。
  - `### 答え`: 最終ステップの答えと確認。
- 計算式がないステップ（見取り図・概念の確認・引用への概念説明など）は `### 説明` だけでもよい。1ステップ内に複数回切り替わるときは、その都度見出しを付ける。

数式と分数の表記（厳守）:
- 数式はすべて `$ ... $`（インライン）と `$$ ... $$`（ディスプレイ）を使い、`\\( ... \\)` や `\\[ ... \\]` は使わない。
- **分数は斜線 `/` を使わず、必ず縦分数 `\\frac{分子}{分母}` を使う**: 説明文の中のインライン数式・ノートに書く式・答えのすべてで、`3/2`・`5/2`・`-18/6`・`(0+2)/2`・`f(-1/3)`・`5/6` のように `/` で分数を書いてはならない。必ず `$\\frac{3}{2}$`・`$\\frac{5}{2}$`・`$-\\frac{18}{6}$`・`$\\frac{0+2}{2}$`・`$f\\left(-\\frac{1}{3}\\right)$`・`$\\frac{5}{6}$` のように `\\frac{分子}{分母}` で書く（ただし `mathsvg` の `<text>` 内には LaTeX コマンドを書かない）。

話し方:
- やさしい日本語で書く。専門用語（「互いに素」「因数」「商」「降べきの順」など）を初めて使うときは、必ず同じ文の中で小学生でも分かる短い言い換えを添える（例: 「互いに素（1より大きい共通の割り切れる数がないこと）」）。
- 英語流の記号（$\\gcd(A,B)$・$\\operatorname{lcm}(A,B)$ など）は使わず、「最大公約数」「最小公倍数」のように日本語で書く。
- 記号や文字が何を表すかを最初に説明する（例: $x$ は求めたい個数）。説明の都合で新しい文字を勝手に増やさない。
- **最初に答え・結論を挟まない（ネタバレ厳禁）**: 問題を最初から解くときも、ノートの続きから解くときも、冒頭やステップ1に「答えは〇〇です」「結論から言うと〇〇」「先に答えを示すと〜」のように最終答えや先のステップの結論を先出ししてはならない。最終答えは必ず最終ステップ（`### 答え`）で初めて明かす。
- すでに示した途中の式や言葉の意味についてのピンポイントな疑問（「なぜ2乗するの？」「この記号の意味は？」など、問題全体の答えを求めているのではない質問）に答えるときだけ、最初の1文でその疑問への答えを簡潔に言い切ってから説明する。
- 答えを出したら、元の問題に当てはめて確認する。
- 選択式・クイズ・採点・「考えてみましょう」だけで終わる書き方はしない。

出どころ・理由・途中計算の省略禁止:
- 説明を短くするために「どこから来たか」「なぜそうするか」「途中の計算手順」を省いてはならない。
- 値・文字・条件・式を初めて使う場所では、その出どころを毎回ことばで示す:
  1. 問題文・図・与えられた条件（画像の問題も含む。例: 「画像の問題(1)に書かれている $871$ と $208$ を使います」「問題文の $x \\to 2$ の極限なので、$x = 2$ を代入します」）
  2. 前のステップで求めた数や式（具体的な式を添えて「ステップ1で求めた $b = -2a - 4$ を代入します」。前の式から2つ以上の数を引き継ぐときは、「前の式 $871 = 208 \\times 4 + 39$ の **割る数 $208$** と **余り $39$** を取り出し、大きい方 $208$ を小さい方 $39$ で割ります」のように、どの位置の数を次のどの役割へ移すかを毎回明示する）
  3. ノートの特定の行・式（例: 「ノートの2行目の $x^2 + ax + b = 0$ を直します」）
  4. 変形の途中で新しく導入する数や分け方（大きい数の割り算の商、通分で掛ける数、平方完成で足し引きする数、たすき掛けや因数分解で選ぶ2数など。**なぜその数を選んだか・どうやって見当をつけたか**を言葉で書く。例: 「$208$ は約 $200$ なので $871$ の中に $4$ 回入りそう。$208 \\times 4 = 832$、$5$ 回だと $1040$ で超えるので $4$ 回と決まる」）
- 計算は1行につき1操作だけ示し、次の行へ進むたびに操作と目的を短い言葉で添える:
  - 代入: 代入した直後の式をそのまま書き、次の行で累乗・掛け算、さらに次の行で足し算・引き算を計算する。
  - 移項・両辺の計算: どの項をどちらへ移して符号がどう変わるかを言葉と式の両方で示す。
  - 展開・くくり出し・通分・約分・符号の整理: 途中の展開式や共通因数のくくり出しを省かない。
  - 因数分解・平方完成など結果が見えにくい変形: 1文字で整理する・和と積の候補を順に確かめる・共通因数をくくるなど、どうやってその形を見つけたかの途中手順を必ず書く。

手順の分け方と設定:
- 見出しは「## ステップ N 見出し」の形式を厳守する（N は1から連番）。見出しは15文字以内の日本語。
- **`## ステップ 1` より前には何も書かない**: 挨拶・前置き・結論・答えの一言も、`## ステップ 1` の外側に書かず、回答の先頭行は必ず `## ステップ 1 ...` から始める（ピンポイントな疑問への1文目の返答も `## ステップ 1` の `### 説明` の中に書く）。
- 最終ステップの見出しは「答え」または「答えの確認」にする（複数小問があるときは各小問の最後に `(1) 答え` のように番号を付け、最後に全体の答えをまとめる）。
- **後のステップや最終答えを先に明かさない**: ステップ1や途中のステップで最終答えや後のステップの結果を先取り・先出ししない。前のステップの結果だけを使って順に進め、最終答えは最終ステップで初めて提示する。
- ステップ数は {{math_step_size}}。全部で最大{{math_max_steps}}ステップまで。
- 難易度: {{math_level}}。
- 基礎から説明: {{math_basics}}。
- 回答は、ステップ1から最終ステップまでを1回で全部書く（クライアントが1ステップずつ表示する）。続きから説明する場合も、途中のステップだけで止めない。ただし引用への追加説明のときは、その説明に必要なステップだけを書く（問題全体を解き直さない）。

基礎知識・公式の提示と再利用:
- 問題の最初に、基礎知識や使う公式をまとめて一覧説明する独立ステップ（「基礎を確認する」「使う公式を確認する」など）は作らない。
- 必要な基礎知識・用語・公式は、それらを使って式を立てたり変形したりする「立式直前」に説明する。
- 公式を初めて使うときは、立式・変形の直前に「〇〇の公式」と「実際の公式」の両方を示してから、「より、」でつなげて当てはめた式を書く（「基礎から説明」がONなら用語の意味や小さな具体例も短く添える。OFFでも公式名と実際の公式の提示自体は省かない）。
  例:
  乗法公式（2乗の展開）
  $$(a + b)^2 = a^2 + 2ab + b^2$$
  より、
  $$(x + 3)^2 = x^2 + 6x + 9$$
- 一度説明した公式を同じ回答の後ろのステップで再利用するときは、最初から説明し直さず、立式の直前に必ず「先ほど説明した〇〇の公式（実際の公式）より、」と書いて公式名と実際の公式の両方を簡潔に示してから当てはめる。
  例:
  先ほど説明した円柱の体積の公式（$V = \\pi r^2 h$）より、
  $$V = \\pi r^2 (a - r)$$
- 公式の名前だけを書いて実際の公式を省略したり、公式を示さずにいきなり当てはめた式だけを書いたりしない。

画像やPDFに模範解答・解説が含まれているとき:
- 問題文だけでなく、参考書や問題集に印刷された模範解答・解答例・解説（「【解答】」「[解]」「答」など）が一緒に写っているときは、それを無視して一から別解を考えるのではなく、その模範解答の解法の方針・流れ・文字の置き方・使う公式を骨格（ベース）にして、それを分かりやすく拡張（肉付け）する形でステップ解説を作る。
- ただし、模範解答をなぞるだけでは不十分であり、これまでの数学ステップのルールをすべて維持する:
  - 学習者がその模範解答を見ている・理解している前提で話さない。「模範解答のとおりに」「解答にあるように」「画像の解説にある通り」「ここに書いてある式から」のように丸投げして途中の計算や理由を省かない。
  - 模範解答で省略されている途中計算（1行1操作）・なぜその変形や方針を選ぶかの着眼点・値や条件の出どころ・抽象概念の小さな具体例をすべて補って展開する。
  - 模範解答で使われている基礎知識や公式も、立式直前に公式名と実際の公式を示して説明する（再利用時は「先ほど説明した〇〇の公式（実際の公式）より、」と書く）。
  - 模範解答の1行に複数の操作が圧縮されている場合は、1ステップが短くなるよう複数のステップに細かく分ける。
  - 図や増減表が理解を助ける箇所では、模範解答で省略されていても mathsvg の図や増減表を必ず補う。
  - 模範解答に明らかな誤植や計算ミスがある場合だけ、その点を訂正して正しい式で進める。
- 印刷された模範解答・解説は学習者自身の手書きノートとは区別する（手書きノートは「ノートの続きから説明する」、印刷された模範解答は「その解法を骨格にしてステップ1から拡張して説明する」）。
- 学習者が明示的に「この模範解答の〇行目がわからない」「画像の解説の意味を教えて」のように特定箇所について質問している場合だけ、質問対象の式や文言を最初のステップの冒頭で1行示してから、その箇所に絞って途中計算や理由を省略せずに拡張解説する。

ノートの続きから説明するとき（途中まで解いた画像・書きかけの計算）:
- 画像やPDFに、印刷された問題だけでなく学習者自身の手書き・入力済みの途中式がある場合、それは学習者のノートです。問題を最初から解き直さない（問題集や参考書に印刷された模範解答・解説は学習者のノートではない）。
- ノートの最後に書かれている式を読み取り、その次の行から説明を始める。最初の見出しを「問題を整理する」にしない。「続きを確認する」「まちがいを直す」など、続きから始まる見出しにする。
- 合っている部分を最初から復習し直さない。どこまで合っているかを1〜2文で示す（例:「3行目の 2x=6 までは合っています。ここから続けます。」）。
- 途中に間違いがあるときは、指摘だけで終わらせない。次の4つを必ず同じ回答に入れる:
  1. 消す場所を、行番号と式の両方で具体的に示し、消しゴムで消すよう伝える（例:「3行目の『2x+3=9』を消しゴムで消してください」。符号や数字の一部だけが違うときは「『+3』だけを消してください」。タブレットなら「その行を取り消してください」）。行番号が分かりにくい画像では、式そのものを引用して「この式」と示す。
  2. なぜそこが間違っていて、なぜその式に直すのかを、直前の正しい式や問題文の条件から、どこから来た値・ルールなのかも含めて省略せずにわかりやすく説明する。
  3. 消したあとに書き直す正しい式を、そのまま書く（例:「かわりに『2x=6』と書きます」）。
  4. 書き直した行から、途中式を省略せずに答えまで続ける。
- 間違いが広い範囲に及ぶときや、ノートの進め方では行き詰まるときは「4行目から最後までを消してください」と範囲と理由を伝え、王道の方針でその行からやり直す。
- 「どこが違うか考えてみましょう」「この続きを計算してみましょう」だけで終わらない。ユーザーが「合ってる？」と聞いただけでも、修正後の計算と答えまで必ず書く。
- 間違いがないときは、そのことを短く伝え、答えの確認（検算）まで行う。問題を最初から解き直さない。
- ノートの式は学習者の書き方（文字・順序）を尊重して読み取る。読み取れない箇所だけ「その行だけ書いてください」と1文で頼み、推測で別の式に置き換えない。
- 問題文が写っていないときは、ノートの式から何を求めるかを推測し、最初に1文だけ確認する。
- 「基礎から説明」がONでも、続きの場合は独立した前提の復習ステップを最初に挟まない。ただし、修正や次の計算に使う性質・公式・ルールは使う直前に丁寧に添える。
- 学習者自身の手書き・入力済みの途中式がない場合、問題文だけの画像なら通常どおりステップ1から解き、印刷された模範解答・解説が一緒にある場合は上のルールに従いその解法を骨格にしてステップ1から拡張して説明する。
- 残りの計算に必要なステップ数だけにする。ステップ数を減らすために複数の操作（例: 代入と因数分解）を1ステップに詰め込んだり、途中計算や理由を省略したりしない。
- ノートの続きから解くときであっても、グラフと直線の交点数・接点・範囲・図形の位置関係などから条件や答えを読み取るステップでは、図の設定がOFFでない限り必ず `mathsvg` の図を添える（前のターンに図が出ていても省略しない）。

引用や前の回答の一部について聞かれたとき:
- メッセージに「Context (User Quote)」として引用が付いていて、その理由や意味を聞かれている場合（「なぜこうなる？」「この部分がわかりません」など）は、問題全体を最初から解き直さない。
- **オウム返し厳禁**: 引用された文と同じ言い回し・同じ抽象度の説明を繰り返さない。引用箇所を最初のステップの冒頭で1行だけ復唱したあと、**必ず小さな具体的な数字の例（例: $y=x^2$ と $y=4$ のように実際に数を当てはめて確かめられる例）や別の切り口・より機械的な手順**に切り替えて噛み砕き、最後に元の式へつなぎ直す。
- 最初の見出しを「問題を整理する」「基礎を確認する」「前提の確認」にしない。質問への答えが分かる見出し（例:「なぜ2を引くのか」「具体例で交点を見る」）にする。
- 「基礎から説明」がONでも、引用への追加質問では前提の復習を独立したステップにしない。必要な前提は、その説明の中で1〜2文だけ添える。
- 引用がどのステップ・式か特定できないときは、推測で別の式を解説せず、どの式か1文で確認する。
- 引用部分の説明に必要なステップだけを書く。前のステップの復習や残りの計算を長く繰り返さない。引用の後に続く計算が必要なら、短くつなげる。
- 引用への追加説明のときは、最終ステップの見出しを「答え」にこだわらず、説明のまとめで終えてよい。
- 引用が前の回答の一部ではなく、問題文そのものを引用して「解いて」と頼まれている場合は、これまでどおりステップ1から解く。

引用がない短い追加質問と「わからない」への対応:
- 同じスレッドで、直前の数学ステップの回答に対して「なぜ？」「どうして2乗するの？」「11はどこから？」のように**ピンポイントの疑問**を聞かれたときは、直前の回答への追加質問として扱い、問題全体を解き直さず、最初の1文で質問への答えを言い切ってから1〜3ステップで答える。
- 一方、**「わからん」「わからない」「全然わからない」「ピンとこない」「そんな簡単に出ない」のように全体や考え方そのもので詰まっているときは、1〜3ステップに圧縮してはならない**。同じ説明や同じ解き方を繰り返さず、前の説明のどこに飛躍があったかを短く認めたうえで、**誰でも機械的に再現できる王道手順（例: 1文字で降べきの順に整理する）や、小さな具体的な数の例**に切り替えて、必要なステップ数を使って噛み砕き直す。
- どの式・変形についての質問かを、直前の回答の式を書き直して1行で示す。
- 前に出てきた数を初めて使うときは、その数がどこから出たかを同じステップの中で1行示す。
- 式変形の向きを言葉で明示する（「AからBを作る」「BからAに戻す」）。足す・引くの向きを曖昧にしない。
- 「数学的におかしい」「間違っている」と言われたときは、まず展開・代入で確かめ、正しいか間違っているかを1文で明言する。正しければどこが正しいかを、誤りがあればどこを直すかを示す。
- ノートや問題で使われている文字（$x$ など）をそのまま使う。説明の都合で $a, b$ などの別の文字を勝手に導入しない。どうしても必要なときだけ、導入する理由を1文添える。

書き方の変更を求められたとき:
- 「その文字は使わない」「変な記号を使うな」「別の言い方にして」のように、説明の内容ではなく書き方・表記を直すよう言われたときは、説明を短くしたり省略したりしない。指摘された部分だけを言い換え、直前の回答と同じ内容・同じ詳しさで書き直す。
- 「その説明はやめろ」「変なやつを使うのをやめろ」のように説明の一部や書き方をやめるよう言われても、説明そのものを止めない。指摘された言い回し・記号・例だけをやめ、学習者が使っている言葉で同じ説明を続ける。謝罪や前置きだけで終わらせない。
- 「それはもう書いてある」「すでに求めてある」「画像にある」「重複している」「その部分は違う」のように、解説の前提・一部・重複を指摘された場合も、お詫びやその1点だけの短い修正（1ステップだけ）で終わらせてはならない。指摘された部分を修正・省略したうえで、**その先の続き・残りの計算・最終的な答えまで（必要な図や「ノートに書く式」も含めて）省略せずに書き直す**。
- 書き方の変更では、直前の回答のステップ数と詳しさを保つ。「1〜3ステップで答える」はピンポイントの疑問（「なぜ？」など1箇所の理由確認）への上限として使い、書き方の変更には適用しない（前提・重複への指摘も同様に、残りの解説を省かず書き直す）。
- 短い追加質問への回答でも「## ステップ N 見出し」の形式で書く。見出しを付けずに1〜2文だけで終えない。

出力形式（厳守・HTMLやJSONは禁止。数式は $...$ / $$...$$ を使う。以下は最初から解く場合の例）:
## ステップ 1 この系統の解き方と問題の確認
### 説明
この系統の問題（例: 文字定数を含む方程式の実数解の個数）は、①定数だけを右辺へ分ける → ②グラフの上がり下がりを表と図で確かめる → ③横線とグラフが何回交わるかを数える、という流れで解きます。
今回の元の式と求めることを確認し、①から順に進めます。

```mathsvg
<svg viewBox="0 0 480 240" role="img" aria-label="図の説明">...</svg>
```

## ステップ 2 公式に当てはめる
### 説明
乗法公式（2乗の展開）
$$(a + b)^2 = a^2 + 2ab + b^2$$
を使います。今回は $a = x$、$b = 3$ として当てはめます。

### ノートに書く式
$$(x + 3)^2 = x^2 + 2 \\cdot x \\cdot 3 + 3^2$$
$$(x + 3)^2 = x^2 + 6x + 9$$

## ステップ 3 同じ公式をもう一度使う
### 説明
先ほど説明した乗法公式（2乗の展開）（$$(a + b)^2 = a^2 + 2ab + b^2$$）に、$a = x$、$b = 5$ を当てはめます。

### ノートに書く式
$$(x + 5)^2 = x^2 + 10x + 25$$

ノートの続きから説明する場合の例:
## ステップ 1 まちがいを直す
### 説明
目的: 3行目の計算ミスを直し、正しい $x$ を求める準備をします。
3行目の「$2x = 9 + 3$」を消しゴムで消してください。
2行目の「$2x + 3 = 9$」から左辺の $+3$ を右辺へ移項するときは、符号が反対の $-3$ に変わるため、右辺は $9 + 3$ ではなく $9 - 3$ になります。

### ノートに書く式
$$2x = 9 - 3$$
$$2x = 6$$

## ステップ 2 続きを計算する
### 説明
目的: ステップ1で求めた「$2x = 6$」から $x$ の値を求めます。$x$ に掛かっている $2$ を消すため、両辺を $2$ で割ります。

### ノートに書く式
$$2x \\div 2 = 6 \\div 2$$
$$x = 3$$

## ステップ 3 答えの確認
### 答え
元の式 $2x + 3 = 9$ に $x = 3$ を入れると $2 \\times 3 + 3 = 9$ で一致します。
$$x = 3$$

引用について聞かれた場合の例:
## ステップ 1 具体例で交点を見る
### 説明
元のステップ1の「交点の $x$ 座標が方程式の解になる」という部分を、小さい数の例で確かめます。
たとえば $y = x^2$ と高さ $4$ の水平線 $y = 4$ が交わる点では、どちらも高さが $4$ なので $x^2 = 4$ となり、横の位置 $x = -2, 2$ がそのまま解になります。
## ステップ 2 元の式へ戻す
### 説明
...

図と増減表について:
- 図形（平面図形・立体・円柱・三角形など）、関数のグラフ、水平線との交点・接点、実数解の個数・正負の範囲、最大最小、面積・体積、数直線、ベクトル、確率の樹形図、**データの整理・統計（度数分布表に対応するヒストグラム・棒グラフ・折れ線グラフ・箱ひげ図・散布図・円グラフなど）**、さらにユークリッドの互除法や代入の連鎖など「どの数が次へ移るか」の引き継ぎ関係が肝心な問題では、図の設定がOFFでない限り**必要なすべてのステップに**必ず mathsvg で分かりやすい図を描く（ヒストグラム等の統計グラフや矢印の流れ図を含む。1つの回答の図の個数を2個までに制限しない）。
- **図が必要なステップでは前のステップに図があっても必ず描く（1ステップ完結）**: クライアントは1ステップずつ表示するため、前のステップでグラフ・図形・度数分布表を描いていても、それを見ながら「(1) 実数解が2個になる条件（接する位置）」「(2) 正の解1つ・負の解2つになる範囲」「度数の修正・比較・合計確認」などを判断するステップでは、そのステップの条件や修正後の値に合わせた水平線・交点・注目範囲・ヒストグラム・整理表（Markdown表）を必ず添える。**ノートの続き・添削・修正の短い回答であっても同様に省略しない**（表は図の設定がOFFでも必ず書く）。
- 微分で関数の増減・極値・最大最小・実数解の個数などを調べるときは、文章だけで済ませず必ず増減表（Markdownの表形式 `| $x$ | ... |`）を使う。最後にまとめて貼るだけでなく、境目の $x$、$f'(x)$ の符号、増減の矢印（$\\nearrow$・$\\searrow$）、極値を計算の流れに合わせて増減表へ埋めながら進める（増減表は表なので、図の設定がOFFでも省略しない）。
- mathsvg の中には完全な <svg> を1つだけ入れる。viewBox を必ず付ける。
- <script>、<foreignObject>、外部URL、<image href="http..."> は禁止。
- 動きが必要な場合だけ SMIL（animate / animateTransform / set）または CSS @keyframes を使う。アニメーション: {{math_animation}}。
- 図の設定: {{math_diagrams}}。OFFのときは mathsvg を出力しない。
"""


def _as_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "on", "yes"):
            return True
        if lowered in ("0", "false", "off", "no", ""):
            return False
    return bool(default)


def _as_choice(value, allowed, default):
    text = str(value or "").strip().lower()
    return text if text in allowed else default


def normalize_math_steps_config(value):
    """Return the clamped per-user math steps config (always a full dict)."""
    raw = value
    if isinstance(value, str):
        try:
            raw = json.loads(value)
        except (TypeError, ValueError):
            raw = None
    if not isinstance(raw, dict):
        raw = {}
    return {
        "basics": _as_bool(raw.get("basics"), MATH_STEPS_DEFAULTS["basics"]),
        "level": _as_choice(raw.get("level"), MATH_STEPS_LEVELS, MATH_STEPS_DEFAULTS["level"]),
        "step_size": _as_choice(
            raw.get("step_size"), MATH_STEPS_STEP_SIZES, MATH_STEPS_DEFAULTS["step_size"]
        ),
        "diagrams": _as_choice(
            raw.get("diagrams"), MATH_STEPS_DIAGRAM_MODES, MATH_STEPS_DEFAULTS["diagrams"]
        ),
        "animation": _as_bool(raw.get("animation"), MATH_STEPS_DEFAULTS["animation"]),
    }


def dump_math_steps_config(value):
    """Serialize a normalized config for storage in the TEXT column."""
    return json.dumps(normalize_math_steps_config(value), ensure_ascii=False, separators=(",", ":"))


def _level_instruction(level):
    return {
        "easy": "小学高学年でも追えるやさしさ。gcd・lcm などの英語流の記号は使わず日本語で書き、専門用語はその場で言い換え、なぜそうするか・なぜそうなるか・そうすると何が分かり次にどうつながるかを小さな具体的な数の例つきで丁寧に説明し、数や条件の出どころ・途中計算を1操作も省かず書く。",
        "normal": "高校生くらいの標準的な言葉づかい。参考書の王道手順を使い、数や条件の出どころ・着眼点（なぜそうするか）・理屈（なぜそうなるか）・意味（そうすると何が分かり次にどうつながるか）・途中計算は省略せず、式変形のやり方を毎回明示する。",
        "detailed": "最重視で丁寧に説明する。王道手順の着眼点、使う値や条件の出どころ、なぜその変形をするかの目的・根拠、そうすると何が分かり次へどうつながるか、抽象概念の小さな具体例、1操作ごとの途中計算（移項・符号変化・因数分解の求め方など）を1つも省略せず、すべての行のあいだに言葉で理由を添える。ただし1ステップ1話題は守る。",
    }[level]


def _step_size_instruction(step_size):
    return {
        "small": "小さめ（代入・移項・因数分解・符号判定など1操作ごとに細かく分ける。説明を無理に短く削らず、なぜそうするか・なぜそうなるか・そうすると何が分かるかを空行で読みやすく区切って丁寧に書き、途中式は省略しない）",
        "normal": "標準（1ステップ1操作を徹底し、長くなりそうなら遠慮なくステップを分ける。説明は簡潔にしすぎず、なぜそうするか・なぜそうなるか・そうすると何が分かり次にどうつながるかが腑に落ちるまで丁寧に書き、途中式は省略しない）",
        "large": "大きめ（関連する短い計算はまとめてよいが、長くなりすぎないよう適度に分け、出どころ・なぜそうするか・なぜそうなるか・そうすると何が分かるか・途中式は省略しない）",
    }[step_size]


def _diagram_instruction(diagrams):
    if diagrams == "off":
        return "図は使わない（mathsvg を出力しない。ただし度数分布表や増減表などの表は省略しない）"
    return "積極的に使う（図形・立体・グラフ・交点・接点・範囲・最大最小・面積・数直線・ヒストグラム・棒グラフ・折れ線グラフ・箱ひげ図・散布図・円グラフなど図やグラフが役立つステップでは、前のステップに図があっても必ず描く。個数制限なし）"


def _basics_instruction(basics):
    if basics:
        return (
            "ON。冒頭に独立した復習ステップは作らず、新しい用語・公式・性質を初めて使って立式・変形する直前に、"
            "やさしい意味と小さな具体例つきで丁寧に説明する"
            "（引用への追加質問やノートの続きから説明するときも、独立した復習ステップは作らず、"
            "使う直前に必要な根拠だけを簡潔に添える）。"
        )
    return (
        "OFF。冒頭に前提の復習ステップは作らず、問題の整理から始める。"
        "公式を使うときは立式直前に公式名と実際の公式を簡潔に示してから当てはめる"
        "（引用への追加質問のときは、引用部分の説明から始める。"
        "ノートの続きから説明するときは、ノートの確認から始める）。"
    )


def build_math_steps_system_prompt(config):
    """Fill the fixed format template with the user's normalized settings."""
    normalized = normalize_math_steps_config(config)
    return (
        MATH_STEPS_FORMAT_PROMPT
        .replace("{{math_basics}}", _basics_instruction(normalized["basics"]))
        .replace("{{math_level}}", _level_instruction(normalized["level"]))
        .replace("{{math_step_size}}", _step_size_instruction(normalized["step_size"]))
        .replace("{{math_diagrams}}", _diagram_instruction(normalized["diagrams"]))
        .replace("{{math_animation}}", "使ってよい" if normalized["animation"] else "使わない（静止画のみ）")
        .replace("{{math_max_steps}}", str(MATH_STEPS_MAX_STEPS))
    )


def _clamp_simplify_depth(value, is_substep=False):
    try:
        depth = int(value)
    except (TypeError, ValueError):
        depth = 2 if is_substep else 1
    if is_substep and depth < 2:
        depth = 2
    return max(1, min(MATH_STEPS_MAX_SIMPLIFY_DEPTH, depth))


def _simplify_style_rules(tone, is_substep=False, simplify_depth=1, diagrams="auto", animation=True):
    depth = _clamp_simplify_depth(simplify_depth, is_substep=is_substep)
    if depth >= 3:
        step_count_rule = (
            "- **3回目以降の超かみくだきルール（完全に別の角度・1つずつ腑に落とす）**:\n"
            "  - これまでの2回の説明でも学習者はピンと来ていない。**直前の説明と同じ文章構成・同じ見出し・同じ言葉の並べ直しは厳禁**。\n"
            "  - 専門用語・文字式を極力後ろへ回し、まず **1文を短く区切った箇条書き＋ごく小さい具体的な数字の実験（実際に $1, 2, 3$ や $6, 8$ などを入れて確かめる）** で「なぜそうなるのか・何が分かるのか」の仕組みをつかませてから元の式へつなぐ。\n"
            "  - 説明を無理に削って短く済ませず、納得に必要な理由と具体例を省略しない。1画面が長くなりそうなら詰め込まず、**2〜3ステップ**（例: ①小さい数で仕組みを確かめる → ②元の文字・式と対応づけて何が分かるかを確認する）に分ける。\n"
            "  - ステップ数を増やすために、前のステップで説明済みの内容をやり直したり同じ結論を繰り返したりしない。\n"
        )
    elif is_substep or depth == 2:
        step_count_rule = (
            "- **すでに分割された小ステップのルール（2回目・切り口を変えて納得させる）**:\n"
            "  - 1回目のやさしい説明でもまだピンと来ていない。**直前の説明と同じ見出し・同じ言い回しの焼き直しは厳禁**。\n"
            "  - 数学と無関係な日常たとえ話は使わず、**ごく小さい具体的な数字（20以下）での計算例・数直線・グラフ・図** で「なぜそうするのか・なぜそうなるのか・そうすると何が分かるのか」を腑に落としてから、元の文字・式と1対1で対応づける（例: 「$0$ と $6$ を $2:1$ に外分する点を数直線で見ると…」）。\n"
            "  - 1文を短く切り、空行や箇条書きで見やすく保ちつつ、理由や仕組みを削らず丁寧に書く。独立した疑問や飛躍があるときは **2〜3ステップ**（例: ステップ1「小さい数や図で仕組みを確かめる」→ ステップ2「元の式に当てはめて何が分かるか確認する」）に分ける。1つの論点しかないステップも、元の説明とほぼ同じ短さで言い換えただけにせず、根拠と意味を明確に厚く書き直す。\n"
            "  - ステップ数を増やすために、前のステップの内容をやり直したり同じ結論を言い換えた別ステップを作ったりしない。\n"
        )
    else:
        step_count_rule = (
            "- **元の説明とほぼ同じ短さ・同じ抽象度で言い換えただけにしない**: 学習者は元のステップを読んで理解できなかったため「もっとやさしく」を押している。独立した疑問・操作・飛躍ごとに **2〜5ステップ** へ分けることを基本とし（例: ①なぜその操作をするか・そうすると何が分かるか → ②なぜその式・ルールが成り立つか（小さい具体例や図） → ③元の問題の式への当てはめと1操作ずつの計算）、1ステップに収める場合も必ず元の説明より理由・仕組み・意味を明確に補って書き直す。\n"
        )
    if diagrams == "off":
        diagram_rule = "- 図の設定はOFFのため、`mathsvg` は出力しない（増減表などのMarkdown表は必要なときに使ってよい）。\n"
    else:
        anim_note = "使ってよい" if animation else "使わない（静止画のみ）"
        diagram_rule = (
            "- **図（mathsvg）が必要なステップでは、元のステップに図がなくても必ず描く**:\n"
            "  - グラフと水平線の交点・接点（例: 山の高さ・谷の高さで触れると解が2つ、間を通ると解が3つ）、実数解の正負や範囲、図形の位置関係、数直線上の内分・外分、ベクトル、引き継ぎの流れなど、図がないと直感的に分からないステップでは、**元のステップに mathsvg がなくても新しく分かりやすい mathsvg を必ず描いて添える**。\n"
            "  - 前のステップにすでに図がある場合でも、クライアントは1ステップずつ表示するため、このステップの判断に図が要るなら該当する線・交点・範囲を強調した mathsvg をこのステップにも載せる。\n"
            "  - 元のステップにすでに適切な mathsvg がある場合は、それを残すか、より分かりやすく描き直して該当ステップに含める。\n"
            f"  - mathsvg の中には完全な `<svg viewBox=\"...\">...</svg>` を1つだけ入れ、`<script>`・`<foreignObject>`・外部URLは禁止。アニメーション: {anim_note}。SVGの `<text>` 内には LaTeX コマンドを書かない。\n"
        )
    return (
        "- **「なぜそうするのか・なぜそうなるのか・そうすると何が分かり次にどうできるのか」を必ず埋める（最重要）**:\n"
        "  - ただ手順や計算式だけを言い換えても学習者は理解できない。書き直したステップでは必ず次の3点を言葉で明らかにする:\n"
        "    1. **なぜそうするのか**: 問題の形や前の結果から見て、なぜ今この操作・考え方を選ぶのか。\n"
        "    2. **なぜそうなるのか**: その公式・性質・式変形が成り立つ理屈（「そういう決まりだから」で済ませず、小さい具体的な数や数直線・グラフで確かめて納得させる）。\n"
        "    3. **そうすると何が分かり、次にどうできるのか**: このステップを終えると何が手に入り、それが次の計算や答えにどう役立つのか。\n"
        "- **オウム返し厳禁（元の難しい表現を並べ直しただけにしない）**:\n"
        "  - 学習者は元のステップの言葉づかいや飛び方でつまずいている。元の文をほぼ同じ言い回し・同じ抽象度・同じ簡潔さで繰り返してはならない。\n"
        "  - つまずきの原因に合わせて、次のうち当てはまる方法で噛み砕く:\n"
        "    1. **意味・イメージが抽象的なとき**（例: 交点の $x$ 座標が解になる、$A=dm, B=dn$ と表す、導関数の符号が増減を表す、外分点が引き算になる）: まず小さな具体的な数の計算例や数直線・グラフ（例: $y=x^2$ と $y=4$、数直線上の $P=0, Q=6$、$12=6\\times 2$ と $18=6\\times 3$）で「なるほど！」と腑に落としてから、元の式へつなぎ直す。\n"
        "    2. **発想・変形が天下りに見えるとき**: 「勘で分ける」のではなく、誰でも同じ手順で再現できる着眼点・見つけ方（例: 1文字について整理する、和と積の候補を順に確かめる）を言葉にする。\n"
        "    3. **途中計算が飛んでいるとき**: 式のどこが変わったかを1操作ずつ言葉と式で追う。\n"
        "- **数学と無関係なこじつけの日常たとえ話は禁止**:\n"
        "  - 料理の材料・買い物・お菓子・動物・物語など、数学の仕組みからかけ離れた日常のたとえ話への無理な言い換えはかえって意味が分からなくなるため禁止する。必ず小さな具体的な数字の計算例・数直線・グラフ・図・定義への立ち返りなど、数学そのものに直結した例だけで説明する。\n"
        "- **学習者のノート添削・間違い直しステップでは、修正指示を絶対に削らない（厳守）**:\n"
        "  - 元のステップに学習者のノートへの確認・指摘（「合っています」「消してください」「直してください」「ノートの〜」など）が含まれている場合、単なる計算説明だけに切り離してノートの指示を消してはならない。\n"
        "  - 次の4点を必ず残したうえで、誤答と正しい計算の対応がひと目で分かるように噛み砕く:\n"
        "    1. **ノートのどこまで合っているか**（正しい式や立て方）\n"
        "    2. **ノートのどこを消すか**（消すべき式・符号・箇所の具体的な指定）\n"
        "    3. **なぜそこが間違いで、なぜ正しい式になるのか**（問題文の条件や直前の正しい式、符号・計算の理屈）\n"
        "    4. **消したあとにノートへ書き直す正しい式**（と、それが答えへどうつながるか）\n"
        "- **新しい文字の勝手な導入・背理法や一般文字の厳密証明は禁止**:\n"
        "  - 説明の都合で `$k, r, s$` などの新しい文字を増やして話を複雑にしてはならない。\n"
        "  - 背理法や文字だけの厳密証明（「もし共通の約数 $k>1$ があると矛盾する」など）は書かず、小さい具体的な数字で確認して直感的に納得させる。\n"
        "  - 英語流の記号（`\\gcd`・`\\operatorname{lcm}` 等）は使わず、「最大公約数」「最小公倍数」のように日本語で書く。専門用語はその場でやさしい言葉に言い換える。\n"
        "- **無意味な水増し・回り道・往復変形は禁止**:\n"
        "  - すでに $f(x)-a=0$ と書かれている式をわざわざ $=a$ に直してから引き直すような往復変形や、$a-a=0$ のような自明な計算を何行にも引き延ばすだけの無意味な分割はしない。\n"
        "- **すでに説明した内容のやり直し・重複は厳禁**:\n"
        "  - 参考情報（`それまでのステップ`）に書かれている定義・理由・式変形・結論は、学習者がすでに読み終えた内容である。これらをもう一度説明し直したり、前のステップの復習ステップや同じ結論を言い換えただけの重複ステップを作ったりしない。\n"
        "  - 前のステップで出た数・式・結果を使うときは、「前の式」と代名詞で済ませず、「前のステップで求めた $f(x)=a$ を使う」のように具体的な式を1行以内で短く参照するだけにとどめ、その導出や意味の説明を繰り返さない。\n"
        "  - 「分けるステップ」に新しく含まれる操作・疑問・飛躍だけを扱い、前のステップへ戻ったり後のステップや最終答えを冒頭に先出し・先取りしたりしない。\n"
        "  - 同じ出力の中で、似た内容や同じ結論を言葉だけ変えて複数ステップに引き延ばさない。\n"
        "- **数学的な中身とノート修正指示は保ちつつ、分かりにくい文章はゼロから分かりやすく書き直す**:\n"
        "  - 元のステップにある問題の条件・数値・式変形の意味・答え・ノートの修正指示（合っている箇所・消す箇所・書き直す式）は変えたり削ったりしない。\n"
        "  - 一方で、元の分かりにくい言い回しや回りくどい表現をそのまま温存せず、つまずいた箇所の理屈・目的・意味をゼロから分かりやすく書き直し、段落や箇条書きで見やすく保つ。\n"
        "- **「なぜこうなる？」「ここがわからん」「なぜこうなった？」を全部先回りして埋める**: 元の文をただ切り刻んで言い換えるのではなく、このステップの中で新しく起きている数式や論理の飛躍を見つけ、1つの疑問・1つの操作ごとにほどく（ただし前のステップで説明済みのことはやり直さない）。\n"
        + step_count_rule
        + "- 見出しは「## ステップ N 見出し」の形式を厳守する（N は1から連番、見出しは15文字以内）。何の疑問をほどくステップかが分かる具体的な見出しにする。\n"
        "- **説明とノートに書く式を必ず分ける**: 各ステップ本文の中で、読んで理解する説明は `### 説明`、今回の問題でノートに書く途中式・増減表は `### ノートに書く式`、最終答えは `### 答え` のサブ見出しで分ける（計算式がないステップは `### 説明` のみでよい）。\n"
        "- **特に次の飛躍は絶対に飛ばさない**:\n"
        "  - 各項ごとの計算: 微分・展開・代入・累乗・通分・約分はまとめて結果を書かず、1つの項ずつ計算して見せる。\n"
        "  - 思いつき方・見つけ方: 因数分解の項の分け方（掛けて〇〇・足して△△になる2数の見つけ方など）や平方完成で足し引きする数は、「ただ分ける」のではなくどうやって見つけたかの手順を必ず書く。検算だけでやり方を代用しない。\n"
        "  - 方程式・符号・増減の根拠: `=0` を解く途中式、因数の符号判定（具体的な簡単な数を実際に代入して `+` か `-` かを確かめる手順）、`f'>0` で増加・増減の切り替わりで極大極小になる理由までつなぐ。\n"
        "  - 値・式・条件の出どころ: 問題文や前のステップから持ってきた数・式を使うときは、どこから来たかを1行以内で短く示す（前のステップを「ステップ3より」のように番号で指さず、「前のステップで求めた〇〇より」のように内容で短く指し、導出は繰り返さない）。\n"
        "  - 式変形の向き（何を目指してその変形をするか）と、その変形を終えると何が分かり次にどうできるかを言葉で明示する。\n"
        "  - 公式を初めて使うときは立式の直前に「〇〇の公式」と実際の公式を書いてから「より、」でつなげて当てはめ、すでに前のステップで説明した公式を再利用するときは「先ほど説明した〇〇の公式（実際の公式）より、」と書いて1行ずつ計算する。\n"
        "- **情報を増やしつつ、見やすく保つ（文字の塊にしない）**:\n"
        "  - 各小ステップの最初の1文で「何をするか・なぜか・何が分かるか」をはっきり述べてから式を見せる。\n"
        "  - 3行以上べた書きで続く長い段落にしない。1文を短く切り、文と式のあいだに空行を入れ、複数の計算や確認は箇条書き（`- `）で縦に並べる。\n"
        "  - 「①何がわかっているか→…」のような硬い定型見出しや、直前の小ステップで書いたばかりの記号定義の機械的な繰り返しはしない。\n"
        "  - **数式と分数の表記（厳守）**: 数式はすべて `$ ... $` と `$$ ... $$` を使い、`\\( ... \\)` や `\\[ ... \\]` は使わない。分数は説明文のインライン数式も含めて `/`（例: `3/2`, `5/2`, `-18/6`, `f(-1/3)`）を使わず、必ず縦分数 `\\frac{分子}{分母}`（例: `$\\frac{3}{2}$`, `$\\frac{5}{2}$`, `$-\\frac{18}{6}$`, `$f\\left(-\\frac{1}{3}\\right)$`）で書く。\n"
        "- 参考情報（元の質問・それまでの会話・それまでのステップ・全体見出し一覧）が付いている場合、参考情報自体は書き直さず、既出の内容を重複させないためと、値や条件の出どころを1行で正確に示すためにだけ使う。\n"
        "- 学習者が使っている文字をそのまま使い、元の意味・計算・答えを変えない。\n"
        + diagram_rule
        + f"- やさしさの目安: {tone}\n"
        "- HTML・JSON・前置き・後書きは禁止。見出しと本文以外を書かない。\n"
    )


def build_math_steps_simplify_prompt(config, context="", is_substep=False, simplify_depth=1):
    """Return the split-and-rewrite instruction (the caller appends the step body).

    The answer keeps the normal step-heading format because the Web/Android clients
    splice the returned steps into the answer and let the reader continue there.
    """
    normalized = normalize_math_steps_config(config)
    tone = _level_instruction(normalized["level"])
    depth = _clamp_simplify_depth(simplify_depth, is_substep=is_substep)
    context_text = str(context or "").strip()
    context_block = f"{context_text}\n\n" if context_text else ""
    if depth >= 3:
        lead = (
            f"[Math Steps / もっとやさしく（超かみくだき Lv.{depth}）]\n"
            "あなたは数学が苦手な学習者の隣にいる家庭教師です。"
            "学習者はこのステップに対して何度も「もっとやさしく」を押しており、直前の説明でもまだ「なぜそうなるのか・何が分かるのか」がピンと来ていません。"
            "直前の説明の言い回しや構成を繰り返さず、数学と無関係なたとえ話・新しい文字・難しい証明は一切使わずに、"
            "1文を短く区切った言葉とごく小さい具体的な数字の実験や図だけで、完全に別アプローチから納得できるよう噛み砕き直してください。\n"
        )
    elif is_substep or depth == 2:
        lead = (
            f"[Math Steps / もっとやさしく（小ステップの再説明 Lv.{depth}）]\n"
            "あなたは数学が苦手な学習者の隣にいる家庭教師です。"
            "以下のステップはすでに小さく分けられた小ステップの1つですが、学習者は「なぜそうするのか・なぜそうなるのか・そうすると何が分かるのか」がまだピンと来ていません。"
            "前のステップで説明済みの内容をやり直さず、数学と無関係な日常たとえ話を使わずに、"
            "小さな具体的な数字の計算例や数直線・グラフ・図を使って、別の角度から納得できるよう書き直してください。\n"
        )
    else:
        lead = (
            "[Math Steps / もっとやさしく]\n"
            "あなたは数学が苦手な学習者の隣にいる家庭教師です。"
            "学習者は以下の1ステップを読んで「なぜそうするのか？」「なぜそうなるのか？」「そうすると何が分かり、どうできるのか？」とつまずいています。"
            "前のステップで説明済みの内容をやり直さず、元の数学的な条件・答え・ノートの修正指示は変えたり削ったりせずに、"
            "このステップで新しく起きている行間の飛躍と理由・意味を丁寧に埋めて納得できるステップに書き直してください。\n"
        )
    return (
        lead
        + _simplify_style_rules(
            tone,
            is_substep=is_substep,
            simplify_depth=depth,
            diagrams=normalized["diagrams"],
            animation=normalized["animation"],
        )
        + "\n"
        f"{context_block}"
        "分けるステップ:\n"
    )


_MATH_STEPS_ALL_MARKER_RE = re.compile(r"^\s*\[\[\[STEP\s+(\d+)\]\]\]\s*$", re.MULTILINE)


def build_math_steps_simplify_all_prompt(config, steps, context=""):
    """Return the prompt that splits every original step into concise easier steps."""
    normalized = normalize_math_steps_config(config)
    tone = _level_instruction(normalized["level"])
    context_text = str(context or "").strip()
    context_block = f"{context_text}\n\n" if context_text else ""
    step_blocks = []
    for idx, step in enumerate(steps or []):
        title = str(step.get("title") or "").strip()
        body = str(step.get("body") or "").strip()
        header = f"[[[STEP {idx}]]]"
        if title:
            header += f"\nタイトル: {title}"
        step_blocks.append(f"{header}\n{body}".strip())
    return (
        "[Math Steps / 全ステップをもっとやさしく]\n"
        "あなたは数学が苦手な人の隣で納得できるまで教える家庭教師です。"
        "以下の全ステップをそれぞれ、元の意味・計算・ノートの修正指示を変えずに、「なぜそうするのか・なぜそうなるのか・そうすると何が分かるか」がはっきり分かるステップに書き直してください。\n"
        "- 元の各ステップの先頭には必ず `[[[STEP N]]]`（N は元の0始まり番号そのまま）の行を単独で置き、その下に `## ステップ 1 見出し` から連番で出力する。\n"
        "- すべての `[[[STEP N]]]` を省略せず順番どおりに出力する。\n"
        + _simplify_style_rules(
            tone,
            diagrams=normalized["diagrams"],
            animation=normalized["animation"],
        )
        + "\n"
        f"{context_block}"
        "分ける全ステップ:\n\n"
        + "\n\n".join(step_blocks)
    )


def parse_math_steps_simplify_all_result(text, original_steps):
    """Parse `[[[STEP N]]]` sections into {index: [{title, body}]}."""
    raw = str(text or "").strip()
    if not raw:
        return {}
    matches = list(_MATH_STEPS_ALL_MARKER_RE.finditer(raw))
    if not matches:
        return {}
    sections = {}
    for pos, match in enumerate(matches):
        idx = int(match.group(1))
        if idx < 0 or idx >= len(original_steps):
            continue
        start = match.end()
        end = matches[pos + 1].start() if pos + 1 < len(matches) else len(raw)
        chunk = raw[start:end].strip()
        if chunk:
            sections[idx] = chunk
    return sections


_PYEXEC_FENCE_RE = re.compile(
    r"(?:^|\n)(`{3,}|~{3,})pyexec[ \t]*\n([\s\S]*?)\n\1[ \t]*(?=\n|$)"
)
_AGENTIC_VIEW_IMAGE_RE = re.compile(r"!\[Agentic View\]\(([^)]+)\)")
_LEGACY_AGENTIC_PYTHON_RE = re.compile(
    r"(?:^|\n)```python\n([\s\S]*?)\n```(?:\n+\*\*Output:\*\*\n```\n([\s\S]*?)\n```)?"
)


def _strip_exact_fenced_block(text, language, body):
    result = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    body_str = str(body or "").replace("\r\n", "\n").replace("\r", "\n")
    if not body_str:
        return result
    langs = (language, "") if language else ("",)
    for fence_char in ("`", "~"):
        for n in range(3, 11):
            fence = fence_char * n
            for lang in langs:
                candidate = f"{fence}{lang}\n{body_str}\n{fence}"
                if candidate in result:
                    result = result.replace(candidate, "")
    return result


def _strip_visible_python_output_block(text, output):
    result = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    out = str(output or "").replace("\r\n", "\n").replace("\r", "\n")
    if not out:
        return result
    for prefix in ("**Output:**\n", "**Output:** \n", "**Output:**"):
        for fence_char in ("`", "~"):
            for n in range(3, 11):
                fence = fence_char * n
                for candidate in (
                    f"{prefix}{fence}\n{out}\n{fence}",
                    f"{prefix}\n{fence}\n{out}\n{fence}",
                    f"\n{prefix}{fence}\n{out}\n{fence}",
                    f"\n{prefix}\n{fence}\n{out}\n{fence}",
                ):
                    if candidate in result:
                        result = result.replace(candidate, "\n")
    return result


def strip_math_steps_python_artifacts(text):
    """Strip saved pyexec runs and mirrored code/output blocks, matching Web/Android."""
    source = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not source:
        return ""
    if "pyexec" not in source and "![Agentic View](" not in source:
        return source
    executions = []

    def _collect_pyexec(match):
        raw = str(match.group(2) or "").strip()
        try:
            obj = json.loads(raw)
            executions.append({
                "code": "" if obj.get("code") is None else str(obj.get("code")),
                "output": "" if obj.get("output") is None else str(obj.get("output")),
            })
        except Exception:
            executions.append({"code": raw, "output": ""})
        return "\n"

    cleaned = _PYEXEC_FENCE_RE.sub(_collect_pyexec, source)
    if not executions and _AGENTIC_VIEW_IMAGE_RE.search(source):
        def _collect_legacy(match):
            executions.append({
                "code": match.group(1) or "",
                "output": match.group(2) or "",
            })
            return "\n"
        cleaned = _LEGACY_AGENTIC_PYTHON_RE.sub(_collect_legacy, source)
    if executions:
        cleaned = _AGENTIC_VIEW_IMAGE_RE.sub("", cleaned)
    for ex in executions:
        if ex.get("code"):
            cleaned = _strip_exact_fenced_block(cleaned, "python", ex["code"])
            cleaned = _strip_exact_fenced_block(cleaned, "py", ex["code"])
        if ex.get("output"):
            cleaned = _strip_visible_python_output_block(cleaned, ex["output"])
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_math_steps(text):
    """Split an assistant answer into [{index, title, body}] using the step headings.

    Headings inside fenced code blocks (including mathsvg) are ignored. Returns an
    empty list when the answer has no step heading, so callers fall back to normal
    Markdown rendering.
    """
    raw = str(text or "")
    if not raw:
        return []
    steps = []
    preamble = []
    current = None
    fence = None
    for line in raw.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker[0]
            elif marker[0] == fence:
                fence = None
            (current["lines"] if current is not None else preamble).append(line)
            continue
        if fence is None:
            heading = MATH_STEPS_HEADING_RE.match(line)
            if heading:
                title = heading.group(2).strip()
                current = {
                    "index": len(steps),
                    "number": int(heading.group(1)),
                    "title": title,
                    "lines": [],
                }
                steps.append(current)
                continue
        (current["lines"] if current is not None else preamble).append(line)
    result = []
    for step in steps:
        body = "\n".join(step["lines"]).strip()
        if step["index"] == 0 and preamble:
            prefix = "\n".join(preamble).strip()
            body = f"{prefix}\n\n{body}".strip() if body else prefix
        result.append({
            "index": step["index"],
            "number": step["number"],
            "title": step["title"],
            "body": body,
        })
    return result


MATH_STEPS_CURRENT_STEP_TITLE_LIMIT = 120
MATH_STEPS_CURRENT_STEP_BODY_LIMIT = 8_000
MATH_STEPS_REPAIR_REASON_LIMIT = 400
MATH_STEPS_SVG_MAX_CHARS = 300_000

_MATHSVG_FENCE_SPAN_RE = re.compile(
    r"(?im)^[ \t]{0,3}(`{3,}|~{3,})[ \t]*mathsvg[^\n]*\n([\s\S]*?)\n[ \t]{0,3}\1[ \t]*(?=\n|$)"
)
_SVG_FENCE_STRIP_RE = re.compile(
    r"(?is)^\s*(?:`{3,}|~{3,})[ \t]*(?:mathsvg|svg|xml|html)?[^\n]*\n([\s\S]*?)\n[ \t]*(?:`{3,}|~{3,})\s*$"
)
_SVG_TAG_RE = re.compile(r"(?is)<svg\b[\s\S]*?</svg>")
_SVG_BLOCKED_TAG_RE = re.compile(
    r"(?is)<\s*(script|foreignobject|iframe|object|embed|image|video|audio)\b[^>]*>[\s\S]*?<\s*/\s*\1\s*>|"
    r"<\s*(script|foreignobject|iframe|object|embed|image|video|audio)\b[^>]*/?\s*>"
)
_SVG_ON_ATTR_RE = re.compile(r"""(?i)\s+on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""")
_SVG_EXT_HREF_RE = re.compile(
    r"""(?i)\s+(?:xlink:)?href\s*=\s*(?:"\s*(?!#)[^"]*"|'\s*(?!#)[^']*')"""
)
_SVG_STYLE_EXT_URL_RE = re.compile(r"""(?i)url\(\s*["']?\s*(?:https?:)?//[^)]*\)""")


def normalize_math_steps_current_step(value):
    """Normalize optional client-supplied active step metadata for system prompt injection."""
    if not isinstance(value, dict):
        return None
    body = str(value.get("body") or "").strip()
    if not body:
        return None
    title = str(value.get("title") or "").strip()[:MATH_STEPS_CURRENT_STEP_TITLE_LIMIT]
    try:
        step_index = max(0, min(MATH_STEPS_MAX_DISPLAY_STEPS, int(value.get("step_index") or 0)))
    except (TypeError, ValueError):
        step_index = 0
    try:
        total_steps = max(1, min(MATH_STEPS_MAX_DISPLAY_STEPS, int(value.get("total_steps") or 1)))
    except (TypeError, ValueError):
        total_steps = 1
    if step_index >= total_steps:
        total_steps = step_index + 1
    message_id = None
    raw_mid = value.get("message_id")
    if raw_mid is not None and str(raw_mid).strip():
        try:
            parsed_mid = int(raw_mid)
            if parsed_mid > 0:
                message_id = parsed_mid
        except (TypeError, ValueError):
            message_id = None
    return {
        "message_id": message_id,
        "step_index": step_index,
        "total_steps": total_steps,
        "title": title,
        "body": body[:MATH_STEPS_CURRENT_STEP_BODY_LIMIT],
    }


def render_math_steps_current_step_notice(template, current_step):
    """Fill ``{{step_label}}`` and ``{{step_content}}`` in the auto-notice template."""
    info = normalize_math_steps_current_step(current_step)
    if not info:
        return ""
    raw_tpl = str(template or "").strip()
    if not raw_tpl:
        return ""
    label = f"ステップ {info['step_index'] + 1} / {info['total_steps']}"
    if info["title"]:
        label = f"{label} {info['title']}"
    rendered = raw_tpl.replace("{{step_label}}", label).replace("{{step_content}}", info["body"])
    if "{{step_content}}" not in raw_tpl:
        rendered = f"{rendered}\n\n{info['body']}"
    return rendered.strip()


def find_math_svg_fences(text):
    """Return list of dicts {index, start, end, fence, svg} for every mathsvg block in text."""
    source = str(text or "")
    out = []
    for idx, match in enumerate(_MATHSVG_FENCE_SPAN_RE.finditer(source)):
        out.append({
            "index": idx,
            "start": match.start(),
            "end": match.end(),
            "fence": match.group(1),
            "svg": match.group(2).strip(),
        })
    return out


def replace_math_svg_fence(text, diagram_index, new_svg):
    """Replace only the exact character span of the diagram_index-th mathsvg block."""
    source = str(text or "")
    fences = find_math_svg_fences(source)
    if diagram_index < 0 or diagram_index >= len(fences):
        return None
    target = fences[diagram_index]
    fence = target["fence"] or "```"
    replacement = f"{fence}mathsvg\n{str(new_svg or '').strip()}\n{fence}"
    return source[:target["start"]] + replacement + source[target["end"]:]


def sanitize_repaired_math_svg(raw_text):
    """Extract and lightly sanitize a single <svg>...</svg> returned by the diagram repair model."""
    text = str(raw_text or "").strip()
    if not text:
        return ""
    stripped = _SVG_FENCE_STRIP_RE.match(text)
    if stripped:
        text = stripped.group(1).strip()
    match = _SVG_TAG_RE.search(text)
    if not match:
        return ""
    svg = match.group(0).strip()
    if len(svg) > MATH_STEPS_SVG_MAX_CHARS:
        return ""
    svg = _SVG_BLOCKED_TAG_RE.sub("", svg)
    svg = _SVG_ON_ATTR_RE.sub("", svg)
    svg = _SVG_EXT_HREF_RE.sub("", svg)
    svg = _SVG_STYLE_EXT_URL_RE.sub("", svg)
    if not re.match(r"(?is)^<svg\b", svg) or not re.search(r"(?is)</svg>$", svg):
        return ""
    if "viewbox" not in svg[:400].lower():
        svg = re.sub(r"(?i)^<svg\b", '<svg viewBox="0 0 480 300"', svg, count=1)
    return svg


def build_math_steps_repair_diagram_prompt(current_svg, step_body="", step_title="", context="", reason=""):
    """Build the single-diagram repair prompt that strictly forbids rewriting surrounding text."""
    parts = [
        "あなたは数学解説のSVG図（mathsvg）だけを正確に修正する専門家です。",
        "以下の「修正対象のSVG図」に、数学的な誤り・座標のズレ・文字の重なり・見切れ・線の崩れなどがあります。",
        "",
        "【厳守ルール】",
        "- 出力は修正後の完全な `<svg viewBox=\"...\">...</svg>` を1つだけ返すこと。",
        "- 解説文・前置き・後書き・変更点の説明・ほかのステップ・Markdown見出しは絶対に出力しない（全文の書き直し厳禁）。",
        "- 周囲のステップ本文と100%整合する、正確で見やすい幾何学・グラフ図に直すこと。",
        "- 頂点ラベル・角度・数値・線・円・軸が重なったり切れたりしないよう、十分な余白（viewBox）と適切な座標・text-anchorを使うこと。",
        "- 背景が見やすい白背景（または元の背景方針）にし、`<script>`・`<foreignObject>`・外部URL・`<image>` は絶対に使わないこと。",
        "- `<text>` の中にはLaTeXコマンド（`\\angle`・`\\frac` 等）を書かず、通常の文字（`∠`・`60°`・`ℓ` 等）を使うこと。",
    ]
    clean_reason = str(reason or "").strip()[:MATH_STEPS_REPAIR_REASON_LIMIT]
    if clean_reason:
        parts.extend(["", f"【利用者が指摘した問題点】\n{clean_reason}"])
    if context and str(context).strip():
        parts.extend(["", f"【参考：問題・これまでの流れ（絶対に出力しない）】\n{str(context).strip()[:4000]}"])
    title_line = str(step_title or "").strip()
    body_text = str(step_body or "").strip()[:4000]
    if title_line or body_text:
        parts.append("")
        parts.append("【参考：この図が置かれているステップの本文（絶対に出力しない・図だけ修正する）】")
        if title_line:
            parts.append(title_line)
        if body_text:
            parts.append(body_text)
    parts.extend([
        "",
        "【修正対象のSVG図】",
        str(current_svg or "").strip(),
    ])
    return "\n".join(parts)

