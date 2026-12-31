# M2(더 강한 강철, ER110) 벽의 신호를 받아 작은 표로 저장하는 코드
# 출처: PIONEER Project, Zenodo 17608626, CC BY 4.0
import base64
import os
import struct
import time
import urllib.error
import urllib.request
import zlib

import numpy as np
import pandas as pd

URL = ("https://zenodo.org/api/records/17608626/files/"
       "4.%20PRODUCTION%20MONITORING.zip/content")
CHUNK = 2_000_000
NAME = "waam-sensor-download/1.0 (student project)"

# 쉬는 시간: (zip 안에서의 시작 위치, 압축된 크기, 압축 푼 크기)
WALLS = {
    60:  (3048992104, 20015537, 36097920),
    30:  (2826529727, 50193136, 93939610),
    90:  (3232526192, 50168657, 93617185),
    120: (2396000316, 50782015, 94664562),
    240: (2610786175, 50248332, 93736043),
}
COLS = {"time": "000_timestamp_rel", "V": "Welding_Voltage",
        "I": "Welding_Current", "W": "Wire_Speed", "layer": "Robot_Layer"}


def get_bytes(start, length):
    """파일의 일부분만 받기. 끊기면 그 조각만 다시 시도."""
    for attempt in range(1, 9):
        try:
            req = urllib.request.Request(URL, headers={
                "Range": f"bytes={start}-{start + length - 1}",
                "User-Agent": NAME,
            })
            with urllib.request.urlopen(req, timeout=60) as res:
                if res.status != 206:
                    raise OSError("서버가 부분 다운로드를 거절함")
                data = res.read(length)
            if len(data) == length:
                time.sleep(1)
                return data
            raise OSError("받다가 끊김")
        except urllib.error.HTTPError as e:
            if e.code == 403:
                raise SystemExit("\n403: 사이트가 거절했습니다. 반복하지 말고 알려주세요.")
            print(f"\n  다시 시도 {attempt}/8 ({e})")
            time.sleep(10 * attempt)
        except Exception as e:
            print(f"\n  다시 시도 {attempt}/8 ({e})")
            time.sleep(3 * attempt)
    raise SystemExit("다운로드 실패: 다시 실행하면 끝난 벽은 건너뜁니다.")


def read_array(raw, name):
    """파일 안에서 이름이 name인 숫자 묶음 꺼내기"""
    pos = raw.index(f'Name="{name}"'.encode())
    pos = raw.index(b">", pos) + 1
    text = raw[pos:raw.index(b"<", pos)].strip()
    count = struct.unpack("<I", base64.b64decode(text[:8])[:4])[0]
    size = 4 * (3 + count)
    cut = 4 * ((size + 2) // 3)
    head = struct.unpack(f"<{3 + count}I", base64.b64decode(text[:cut])[:size])
    body = base64.b64decode(text[cut:])
    out, p = [], 0
    for length in head[3:]:
        out.append(zlib.decompress(body[p:p + length]))
        p += length
    return np.frombuffer(b"".join(out), "<f8")


os.makedirs("WAAM", exist_ok=True)
for rest, (offset, packed, full) in WALLS.items():
    path = f"WAAM/M2_{rest}.csv"
    if os.path.exists(path):
        print(f"{rest}초 벽: 이미 있음")
        continue

    head = get_bytes(offset, 30)
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    begin = offset + 30 + name_len + extra_len
    parts, done = [], 0
    while done < packed:
        size = min(CHUNK, packed - done)
        parts.append(get_bytes(begin + done, size))
        done += size
        print(f"\r{rest}초 벽: {done / packed:4.0%}", end="")
    raw = zlib.decompress(b"".join(parts), -15)
    if len(raw) != full:
        raise SystemExit(f"{rest}초 벽: 크기가 안 맞습니다.")

    df = pd.DataFrame({k: read_array(raw, v) for k, v in COLS.items()})
    df["z"] = read_array(raw, "Points").reshape(-1, 3)[:, 2]
    df = df[df["I"] > 20]                    # 불꽃이 켜진 줄만 남기기
    df.to_csv(path + ".part", index=False)
    os.replace(path + ".part", path)         # 다 써진 뒤에 이름 바꾸기
    print(f"  완료 ({len(df):,}줄, {int(df['layer'].nunique())}층)")

print("\n전부 끝!")
