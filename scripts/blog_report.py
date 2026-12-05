"""
ブログのアクセス解析CSV（GA4・はてなブログ・note等のエクスポート）を集計し、
Markdownの下書きレポートを標準出力に出す。

使い方:
    python3 scripts/blog_report.py [CSVのパス]   # 省略時は blog/data/ の最新CSV

列名は日本語・英語の代表的なものを自動判別する。判別できなかった列は
「不明」として報告する（推測で補わない）。
"""
import sys
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "blog" / "data"

CANDIDATES = {
    "page": ["pageTitle", "ページタイトル", "ページパス", "ページ", "タイトル", "記事", "page title", "page path",
             "page", "title", "url"],
    "views": ["screenPageViews", "表示回数", "ページビュー", "pv", "views", "pageviews", "閲覧数", "アクセス数"],
    "users": ["totalUsers", "activeUsers", "ユーザー", "アクティブユーザー", "users", "active users", "ユニークユーザー", "uu"],
    "date": ["日付", "日", "date", "day"],
    "channel": ["sessionDefaultChannelGroup", "デフォルト チャネル グループ", "channel", "流入元"],
    "sessions": ["sessions", "セッション"],
    "time": ["userEngagementDuration", "平均エンゲージメント時間", "平均滞在時間", "average engagement time", "avg. session duration"],
}


def pick(df, key):
    cols = {c.strip().lower(): c for c in df.columns}
    for cand in CANDIDATES[key]:
        if cand.lower() in cols:
            return cols[cand.lower()]
    return None


def read_csv(path):
    """先頭に説明行（GA4 Reports Builderの Last Run On 等）があっても、見出し行を探して読む"""
    import csv, io
    text = None
    for enc in ("utf-8-sig", "cp932"):
        try:
            text = Path(path).read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise SystemExit(f"文字コードを判別できません: {path}")
    rows = list(csv.reader(io.StringIO(text)))
    keys = {c.lower() for k in ("page", "views", "date", "channel") for c in CANDIDATES[k]}
    start = next((i for i, r in enumerate(rows) if sum(c.strip().lower() in keys for c in r) >= 2), 0)
    body = [r for r in rows[start:] if any(c.strip() for c in r)]
    return pd.DataFrame(body[1:], columns=[c.strip() for c in body[0]])


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        files = sorted(DATA_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime)
        if not files:
            print("NO_DATA: blog/data/ にCSVがありません")
            return
        path = files[-1]

    df = read_csv(path)
    page, views, users, date, tm, ch = (pick(df, k) for k in ("page", "views", "users", "date", "time", "channel"))
    print(f"# ブログ解析レポート（下書き）\n\n- 入力: `{path.name}`（{len(df)}行）")
    print(f"- 判別した列: 記事={page} / 閲覧={views} / ユーザー={users} / 日付={date} / 滞在={tm}")
    if views is None:
        print("\n⚠️ 閲覧数の列を判別できませんでした。列名:", list(df.columns))
        return
    df[views] = pd.to_numeric(df[views], errors="coerce").fillna(0)

    print(f"\n## 合計\n- 閲覧数: {int(df[views].sum()):,}")
    if users:
        df[users] = pd.to_numeric(df[users], errors="coerce").fillna(0)
        print(f"- ユーザー数（行の合計。重複を含み得る）: {int(df[users].sum()):,}")

    if date:
        d = df.copy()
        d[date] = pd.to_datetime(d[date].astype(str), errors="coerce", format="mixed")
        d = d.dropna(subset=[date])
        if len(d):
            end = d[date].max()
            cur = d[d[date] > end - pd.Timedelta(days=7)][views].sum()
            prev = d[(d[date] <= end - pd.Timedelta(days=7)) & (d[date] > end - pd.Timedelta(days=14))][views].sum()
            print(f"\n## 直近7日 vs その前7日（{end.date()}まで）")
            if prev > 0:
                print(f"- {int(cur):,} vs {int(prev):,}（{(cur / prev - 1) * 100:+.1f}%）")
            else:
                print(f"- 直近7日 {int(cur):,}／前の7日はデータなし")

    if ch and views:
        c = df.groupby(ch)[views].sum().sort_values(ascending=False)
        print("\n## 流入チャネル別の閲覧")
        for k, v in c.items():
            print(f"- {k} — {int(v):,}（{v / c.sum() * 100:.0f}%）")

    if page:
        g = df.groupby(page)[views].sum().sort_values(ascending=False)
        print("\n## 閲覧数の多い記事 TOP10")
        for i, (k, v) in enumerate(g.head(10).items(), 1):
            print(f"{i}. {k} — {int(v):,}")
        print(f"\n## 上位3記事の占有率: {g.head(3).sum() / g.sum() * 100:.1f}%" if g.sum() else "")
        if len(g) > 10:
            print("\n## 閲覧数の少ない記事 BOTTOM5（改善・統合の候補）")
            for k, v in g.tail(5).items():
                print(f"- {k} — {int(v):,}")


if __name__ == "__main__":
    main()
