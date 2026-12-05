# ブログ分析（週次・自動）

1. アクセス解析（GA4・はてなブログ・note等）からCSVをエクスポートし、`blog/data/` に置く
   （ファイル名は日付入りがおすすめ: `2026-12-07.csv`）
2. 毎週月曜の朝に自動実行され、`blog/reports/YYYY-MM-DD.md` が作られてコミットされる
3. 新しいCSVが無い週は、レポートを作らずに終わる

担当: `.claude/agents/blog-analyst.md`（分析）→ `.claude/agents/blog-improver.md`（改善案の下書き） ／ 集計: `scripts/blog_report.py` ／ 記憶: `memory/`

列名は日本語・英語の代表的なものを自動判別する（記事名・閲覧数・ユーザー・日付）。
判別できないときはレポートにそう書かれる。

## 改善案
分析のあと、改善担当が `blog/improvements/YYYY-MM-DD.md` に下書きを作る
（タイトル案・導入文・追記・新記事の骨子。最大3つ）。選んでブログに貼るのは書き手。
