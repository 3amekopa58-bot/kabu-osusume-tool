"""
Telegram通知の初期設定を手伝う。トークンやIDは**画面に出さない**。

背景: ntfy.sh は200を返したあとFirebaseへの配信が429で弾かれ、端末に
出ないことがある（ntfy#2249・iOSは回避策なし）。通知を2経路にして
片方が死んでも届くようにするための設定スクリプト（4.4-89）。

使い方:
  1) Telegramで @BotFather に /newbot を送り、botを作ってトークンを受け取る
  2) .env に 1行足す:  TELEGRAM_BOT_TOKEN=（受け取ったトークン）
  3) 作ったbotとのチャットを開き、何か1通送る（/start でよい）
  4) ./venv/bin/python -I scripts/telegram_setup.py
     → chat_id を取得して .env に TELEGRAM_CHAT_ID として書き込む
  5) ./venv/bin/python -I scripts/telegram_setup.py --test
     → テスト通知を送る
"""
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ENV = Path(__file__).resolve().parent.parent / ".env"


def read_env() -> dict:
    d = {}
    if ENV.exists():
        for line in ENV.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def put_env(key: str, value: str) -> None:
    """.env の1行を追記または置換する（既存の並びは壊さない）。"""
    text = ENV.read_text(encoding="utf-8") if ENV.exists() else ""
    if not text.endswith("\n") and text:
        text += "\n"
    if re.search(rf"(?m)^{re.escape(key)}=", text):
        text = re.sub(rf"(?m)^{re.escape(key)}=.*$", f"{key}={value}", text)
    else:
        text += f"{key}={value}\n"
    ENV.write_text(text, encoding="utf-8")
    os.chmod(ENV, 0o600)


def api(token: str, method: str, params: dict = None):
    url = f"https://api.telegram.org/bot{token}/{method}"
    data = urllib.parse.urlencode(params).encode() if params else None
    try:
        with urllib.request.urlopen(
                urllib.request.Request(url, data=data), timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # ⚠️ 例外の文字列にURL（＝トークン）が入るので、そのまま出さない
        sys.exit(f"Telegram APIが {e.code} を返しました。"
                 f"{'トークンが違う可能性があります。' if e.code == 401 else ''}")


def main():
    env = read_env()
    token = env.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        sys.exit("TELEGRAM_BOT_TOKEN が .env にありません。"
                 "上の使い方 1) 2) を先に済ませてください。")

    if "--test" in sys.argv:
        chat = env.get("TELEGRAM_CHAT_ID", "")
        if not chat:
            sys.exit("TELEGRAM_CHAT_ID がありません。先に --test なしで実行してください。")
        api(token, "sendMessage", {"chat_id": chat,
                                   "text": "テスト通知です。これが届けば2経路目は生きています。"})
        print("テスト通知を送りました。Telegramを確認してください。")
        return

    me = api(token, "getMe")
    if not me.get("ok"):
        sys.exit("トークンが無効です。")
    print(f"bot名: @{me['result'].get('username')}")

    upd = api(token, "getUpdates")
    chats = []
    for u in upd.get("result", []):
        msg = u.get("message") or u.get("channel_post") or {}
        cid = (msg.get("chat") or {}).get("id")
        if cid is not None and cid not in chats:
            chats.append(cid)
    if not chats:
        sys.exit("まだこのbotへのメッセージがありません。"
                 "Telegramでbotとのチャットを開き /start を送ってから、"
                 "もう一度実行してください。")
    if len(chats) > 1:
        print(f"⚠️ 複数のチャットが見つかりました（{len(chats)}件）。最新を使います。")
    put_env("TELEGRAM_CHAT_ID", str(chats[-1]))
    print("TELEGRAM_CHAT_ID を .env に書きました（値は表示しません）。")
    print("次: ./venv/bin/python -I scripts/telegram_setup.py --test")


if __name__ == "__main__":
    main()
