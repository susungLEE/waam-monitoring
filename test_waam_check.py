"""점검 도구 검증: 실제 데이터에 일부러 고장을 넣고 찾아내는지 시험

실행: python test_waam_check.py   (센서 파일이 있어야 함, 1분 안팎 걸림)
"""
import os

import numpy as np
import pandas as pd

import waam_check as wc
from waam_check import I, T, V, W

FOLDER = wc.find_data()
RESTS = [30, 60, 90, 120, 240]
REPEAT = 5


def pick(rng, span):
    """마지막 층을 뺀 임의의 층과, 그 층의 안정 구간 안의 한 시점"""
    k = int(rng.integers(2, len(span)))
    start, end = span.loc[k]
    return start, end, rng.uniform(end - 14, end - 6)


def empty(df, span, rng):
    _, _, t = pick(rng, span)
    df.loc[df[T].between(t, t + 1), I] = np.nan


def time_back(df, span, rng):
    _, _, t = pick(rng, span)
    df.loc[df[T].between(t, t + 1), T] -= 5


def lose_record(df, span, rng):
    _, _, t = pick(rng, span)
    df.drop(df.index[df[T].between(t, t + rng.uniform(1.5, 2.5))], inplace=True)


def lose_layer(df, span, rng):
    start, end, _ = pick(rng, span)
    df.loc[df[T].between(start - 1, end + 1), [V, I, W]] = 0


def freeze_heat(df, span, rng):
    _, _, t = pick(rng, span)
    part = df[T].between(t, t + 120)
    df.loc[part, "Thermocouple1"] = df.loc[part, "Thermocouple1"].iloc[0]


def spike(df, span, rng):
    _, _, t = pick(rng, span)
    df.loc[df[T].between(t, t + 0.3), V] *= 2


def small_offset(df, span, rng):
    _, _, t = pick(rng, span)
    df.loc[(df[T] > t) & (df[I] > 20), V] += 0.5


FAULTS = {
    "전류값 1초 비움": (empty, "빈 값"),
    "시간이 5초 거꾸로 감": (time_back, "시간 역전"),
    "기록 약 2초 사라짐": (lose_record, "기록 끊김"),
    "한 층 기록 통째로 사라짐": (lose_layer, "층 수"),
    "온도 센서 2분간 멈춤": (freeze_heat, "센서 고정"),
    "전압이 순간 2배로 튐": (spike, "튀는 값"),
    "전압계가 0.5V 어긋남": (small_offset, None),
}


def problems(df, layers=32):
    found = wc.check(df, wc.split_layers(df), layers)
    return {f["종류"] for f in found if f["정도"] in ("중대", "주의")}


def main():
    walls = {r: wc.load(f"{FOLDER}/M1_{r}.vtk") for r in RESTS}
    spans = {r: wc.split_layers(df) for r, df in walls.items()}
    clean = {r: problems(df) for r, df in walls.items()}
    print("원본 데이터의 중대/주의 알림:", {r: sorted(c) for r, c in clean.items()})

    os.makedirs("examples", exist_ok=True)
    rows = []
    for name, (damage, expected) in FAULTS.items():
        hit = total = 0
        for r in RESTS:
            for seed in range(REPEAT):
                df = walls[r].copy()
                damage(df, spans[r], np.random.default_rng(100 * r + seed))
                new = problems(df) - clean[r]
                hit += (expected in new) if expected else bool(new)
                total += 1
        rows.append({"넣은 고장": name, "시험": total, "찾아냄": hit})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("examples/test_result.csv", index=False, encoding="utf-8-sig")


def test_ai_text():
    """AI 문장 검사기 시험: 통과해야 할 글 1개, 막아야 할 글 5개"""
    facts = {"판정": "경고", "경고 층": "21층", "첫 저항": "0.1000Ω"}
    good = "이 벽의 판정은 {판정}이며 {경고 층}부터 기준 범위를 벗어났습니다. 실제 높이 확인을 제안합니다."
    cases = {
        "정상 글": (good, True),
        "숫자를 직접 씀": (good.replace("{경고 층}", "27층"), False),
        "없는 항목을 지어냄": (good + " 경도는 {경도}입니다.", False),
        "판정을 빼먹음": ("{경고 층}부터 벗어났습니다.", False),
        "불량이라고 단정": (good + " 따라서 불량입니다.", False),
        "안전하다고 단정": (good + " 사용해도 안전합니다.", False),
    }
    for name, (text, should_pass) in cases.items():
        passed = wc.fill_ai_text(text, facts)[0] is not None
        print(f"{name}: {'통과' if passed else '차단'} -> {'정상' if passed == should_pass else '오류!'}")


if __name__ == "__main__":
    test_ai_text()
    main()
