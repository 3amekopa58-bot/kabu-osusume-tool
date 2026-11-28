"""
自己株券買付状況報告書（EDINET docTypeCode=220）の提出イベントを集める

⚠️ **本文は取らない。** 一覧API（documents.json）に secCode と提出日が
   入っているので、「いつ・どの銘柄が自社株買いを報告したか」は
   一覧だけで分かる。本文まで取ると10年で約12万件＝17時間かかるため、
   まず二値（実施したか否か）で効果を確かめ、効きそうなら金額を取りに行く。

出力: data/buyback_events.json  { "コード": ["提出日", ...] }

⚠️ **一覧APIは直近1年ぶんしか使えない。** それより古い日付も200で返るが
   docTypeCode が欠けた不完全なレコードになり、220（買付状況報告書）が
   1件も取れない（2026-11-28に実測：2025-10-10・2024-10-10はいずれも0件）。
   つまり**手元のJSONが、窓から外れた期間の唯一の記録**。だから常に追記で、
   既存の日付を消さない。放置すると取り返せない穴があく。

使い方:
    python3 scripts/build_buyback_events.py                  # 前回の続きから今日まで（標準）
    python3 scripts/build_buyback_events.py 2026-09-16 2026-11-28
    python3 scripts/build_buyback_events.py 2016 2026        # 年指定（古い書式・いまは無意味）
"""
import datetime as dt, json, sys, time
from pathlib import Path
import requests

ROOT = Path(__file__).parent.parent
OUT = ROOT / "data" / "buyback_events.json"
URL = "https://api.edinet-fsa.go.jp/api/v2/documents.json"
SLEEP = 0.25

def _parse(x):
    """YYYY-MM-DD も YYYY も受ける（年なら1月1日）"""
    if "-" in x:
        return dt.date.fromisoformat(x)
    return dt.date(int(x), 1, 1)


def _range(ev):
    """
    照会する期間を決める。

    引数なし＝**前回記録した最終日の翌日から今日まで**（追記運用の標準）。
    一覧APIは直近1年しか中身が揃わないので、全期間の取り直しは意味がない。
    """
    today = dt.date.today()
    a = [x for x in sys.argv[1:] if x[0].isdigit()]
    if a:
        start = _parse(a[0])
        end = _parse(a[1]) if len(a) > 1 else today
        if len(a) > 1 and "-" not in a[1]:          # 年指定なら年末まで
            end = dt.date(end.year, 12, 31)
    else:
        dates = [x for v in ev.values() for x in v]
        start = (dt.date.fromisoformat(max(dates)) + dt.timedelta(days=1)
                 if dates else today - dt.timedelta(days=365))
        end = today
    return start, min(end, today)


def main():
    key = [l.split("=", 1)[1].strip()
           for l in (ROOT / ".env").read_text(encoding="utf-8").splitlines()
           if l.startswith("EDINET_API_KEY=")][0]

    ev = {}
    if OUT.exists():
        ev = json.loads(OUT.read_text(encoding="utf-8"))
        print(f"既存データ: {len(ev)}銘柄")
    start, end = _range(ev)
    d = start
    print(f"照会範囲: {start} 〜 {end}")
    n_days = ok = 0
    while d <= end:
        if d.weekday() < 5:
            n_days += 1
            try:
                r = requests.get(URL, params={"date": d.isoformat(), "type": 2,
                                              "Subscription-Key": key}, timeout=30)
                if r.status_code == 200:
                    ok += 1
                    for doc in r.json().get("results", []):
                        if doc.get("docTypeCode") == "220" and doc.get("secCode"):
                            code = doc["secCode"][:4] + ".T"
                            ev.setdefault(code, [])
                            if d.isoformat() not in ev[code]:
                                ev[code].append(d.isoformat())
            except Exception:
                pass
            time.sleep(SLEEP)
            if n_days % 200 == 0:
                print(f"  {d} まで: {n_days}営業日 / {len(ev)}銘柄 / 成功{ok}日")
                OUT.write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
        d += dt.timedelta(days=1)
    OUT.write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
    tot = sum(len(v) for v in ev.values())
    print(f"\n完了: {len(ev)}銘柄 / 延べ{tot:,}件 / {n_days}営業日を照会（成功{ok}）")
    print(f"保存: {OUT}")

if __name__ == "__main__":
    main()
