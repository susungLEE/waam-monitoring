# M1(ER70S-6) 벽의 센서 데이터만 골라 받는 코드 (전체 3.3GB 중 약 36MB)
# 출처: PIONEER Project, Zenodo 17608626, CC BY 4.0
# 추가 설치 없이 파이썬만 있으면 실행됩니다.
import os
import struct
import time
import urllib.error
import urllib.request
import zlib

URL = ("https://zenodo.org/api/records/17608626/files/"
       "4.%20PRODUCTION%20MONITORING.zip/content")
FOLDER = "WAAM"          # 저장할 폴더
CHUNK = 2_000_000        # 한 번에 2MB씩 받기 (끊겨도 그 조각만 다시 받음)
NAME = "waam-sensor-download/1.0 (student project)"  # 사이트에 밝히는 프로그램 이름

# 저장할 이름: (zip 안에서의 시작 위치, 압축된 크기, 압축 푼 크기)
# 이름 뒤 숫자는 층 사이에 쉰 시간(초)
FILES = {
    "M1_30.csv":  (1275234785, 7377314, 70562672),
    "M1_0.vtk":   (349175690, 2941805, 27621529),
    "M1_30.vtk":  (1282612247, 5115789, 46688026),
    "M1_60.vtk":  (1606607868, 4793120, 42618394),
    "M1_90.vtk":  (1986855682, 4142886, 37290265),
    "M1_120.vtk": (559760356, 4799479, 44515833),
    "M1_240.vtk": (922379942, 7297532, 63939141),
}


def get_bytes(start, length):
    """파일의 일부분만 받기. 실패하면 최대 8번 다시 시도."""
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
                time.sleep(1)      # 사이트에 부담 주지 않게 잠깐 쉬기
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
    raise SystemExit("다운로드 실패: 잠시 뒤 다시 실행하면 받은 파일은 건너뜁니다.")


os.makedirs(FOLDER, exist_ok=True)

for name, (offset, packed, full) in FILES.items():
    path = os.path.join(FOLDER, name)
    if os.path.exists(path) and os.path.getsize(path) == full:
        print(f"{name}: 이미 있음")
        continue

    head = get_bytes(offset, 30)
    if head[:4] != b"PK\x03\x04":
        raise SystemExit("파일 위치가 달라졌습니다. 원본이 바뀐 것 같아요.")
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    begin = offset + 30 + name_len + extra_len

    parts, done = [], 0
    while done < packed:
        size = min(CHUNK, packed - done)
        parts.append(get_bytes(begin + done, size))
        done += size
        print(f"\r{name}: {done / packed:4.0%}", end="")

    data = zlib.decompress(b"".join(parts), -15)
    if len(data) != full:
        raise SystemExit(f"{name}: 크기가 안 맞습니다.")
    with open(path, "wb") as f:
        f.write(data)
    print("  완료")

print("\n전부 끝! 저장 위치:", os.path.abspath(FOLDER))
