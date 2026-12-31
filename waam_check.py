"""WAAM 공정 데이터 자동 점검 도구

벽 하나의 센서 파일을 넣으면 순서대로 처리합니다.
  1) 기록 점검  2) 층 나누기  3) 이상 층 판정  4) 그래프와 점검 일지 저장

숫자는 전부 이 코드가 계산합니다. AI는 문장만 쓰고 숫자를 직접 쓸 수 없습니다.
"""
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V, I, W, T = "Welding_Voltage", "Welding_Current", "Wire_Speed", "timestamp_rel"
REST_GAP = 3        # 이 시간(초) 넘게 신호가 그대로면 쉬는 중
MIN_LAYER = 5       # 이 시간(초)보다 짧은 신호는 층으로 세지 않음
STUCK = 60          # 온도값이 이 시간(초) 넘게 그대로면 센서 고정으로 의심
MAX_GAP = 1         # 기록 간격이 이 시간(초)을 넘으면 끊김


# ---------------------------------------------------------------- 1) 불러오기
def find_data():
    """센서 파일이 있는 폴더 찾기"""
    for folder in ("WAAM", "..", "../WAAM"):
        if os.path.exists(f"{folder}/M1_30.vtk"):
            return folder
    raise FileNotFoundError("데이터가 없습니다. download_m1.py를 먼저 실행해주세요.")


def load(path):
    """vtk 파일을 표로 바꾸기"""
    raw = open(path, "rb").read()
    pos = raw.index(b"POINTS ")
    n = int(raw[pos:pos + 40].split(b" ")[1])
    pos = raw.index(b"\n", pos) + 1
    table = {"z": np.frombuffer(raw, ">f8", 3 * n, pos).reshape(n, 3)[:, 2].astype(float)}
    for m in re.finditer(rb"\n(\w+) 1 %d (double|vtktypeint64)\n" % n, raw):
        kind = ">f8" if m[2] == b"double" else ">i8"
        table[m[1].decode()] = np.frombuffer(raw, kind, n, m.end()).astype(float)
    return pd.DataFrame(table)


# ---------------------------------------------------------------- 2) 층 나누기
def split_layers(df):
    """신호가 바뀌는 동안은 쌓는 중, 오래 그대로면 쉬는 중으로 보고 층 나누기"""
    changed = (df[[V, I, W]].diff().abs() > 0).any(axis=1)
    live = df[changed & (df[I] > 20)]
    number = (live[T].diff() >= REST_GAP).cumsum() + 1
    span = live.groupby(number)[T].agg(start="min", end="max")
    span = span[span["end"] - span["start"] >= MIN_LAYER]     # 순간 신호는 층이 아님
    return span.set_axis(range(1, len(span) + 1))


def steady(df, span):
    """층마다 아크가 안정된 구간(끝나기 16초 전 ~ 0.5초 전)만 꺼내기"""
    for k, (start, end) in span.iterrows():
        yield k, df[df[T].between(max(start, end - 16), end - 0.5) & (df[I] > 20)]


# ---------------------------------------------------------------- 3) 기록 점검
def check(df, span, layers):
    """기록 문제 찾기. '중대'가 하나라도 있으면 이상 층 판정을 하지 않음"""
    found = []

    def add(level, kind, text):
        found.append({"정도": level, "종류": kind, "내용": text})

    missing = int(df[[T, V, I, W]].isna().sum().sum())
    if missing:
        add("중대", "빈 값", f"시간·전압·전류·와이어 속도에 빈 값 {missing}개")
    back = int((df[T].diff() < 0).sum())
    if back:
        add("중대", "시간 역전", f"시간이 거꾸로 간 곳 {back}군데")
    if len(span) != layers:
        add("중대", "층 수", f"계획 {layers}층, 기록에서 찾은 층 {len(span)}층")

    build = df[df[T] <= span["end"].iloc[-1]] if len(span) else df
    gaps = df[T].diff()
    for i in gaps.index[gaps > MAX_GAP]:
        during = df[T][i] <= build[T].iloc[-1]
        add("주의" if during else "참고", "기록 끊김",
            f"{df[T][i] - gaps[i]:.0f}초부터 {gaps[i]:.1f}초 동안 기록 없음"
            + ("" if during else " (쌓기가 끝난 뒤)"))

    for k in range(1, 9):
        col = f"Thermocouple{k}"
        if col not in df:
            continue
        x = build[col]
        if x.nunique() == 1:
            add("참고", "미연결 센서", f"온도 센서 {k}번이 처음부터 끝까지 {x.iloc[0]:.0f}로 고정")
            continue
        same = (x != x.shift()).cumsum()
        times = build.groupby(same)[T].agg(["first", "last"])
        longest = (times["last"] - times["first"]).max()
        if longest > STUCK:
            add("주의", "센서 고정", f"온도 센서 {k}번이 {longest:.0f}초 동안 같은 값")

    if len(span) > 2:
        length = span["end"] - span["start"]
        odd = length.index[(length - length.median()).abs() > 0.15 * length.median()]
        if len(odd):
            add("주의", "층 시간", f"쌓은 시간이 다른 층과 다른 층: {list(map(int, odd))}")

    for k, part in steady(df, span):
        for col, unit in [(V, "V"), (I, "A")]:
            x, mid = part[col], part[col].median()
            if len(x) and ((x - mid).abs() > 0.5 * mid).any():
                worst = x.loc[(x - mid).abs().idxmax()]
                add("주의", "튀는 값", f"{k}층에서 {col}가 {worst:.0f}{unit}까지 튐 (평소 {mid:.0f}{unit})")
    return found


# ---------------------------------------------------------------- 4) 이상 층 판정
def layer_table(df, span):
    """층별 평균 전압, 전류, 겉보기 저항과 로봇 높이"""
    rows = [{"layer": k, "V": p[V].mean(), "I": p[I].mean(), "z": p["z"].median()} for k, p in steady(df, span)]
    out = pd.DataFrame(rows).set_index("layer")
    out["R"] = out["V"] / out["I"]
    return out


def make_limits(path):
    """기준 벽(1층 제외)의 평균 ± 3 x 표준편차"""
    df = load(path)
    r = layer_table(df, split_layers(df))["R"].iloc[1:]
    return r.mean() - 3 * r.std(), r.mean() + 3 * r.std()


def judge(table, limits):
    """기준을 벗어난 층과, 3층 연속으로 벗어나 경고가 울린 층 찾기"""
    r = table["R"].iloc[1:]
    out = (r < limits[0]) | (r > limits[1])
    run = out.rolling(3).sum() == 3
    return [int(k) for k in r.index[out]], int(run.idxmax()) if run.any() else None


# ---------------------------------------------------------------- 5) AI 문장 검사
BANNED = ["불량", "결함", "합격", "안전", "최적", "완벽", "증명", "보장"]


def fill_ai_text(text, facts):
    """AI가 쓴 글을 검사하고, {이름} 자리에 코드가 계산한 숫자 넣기"""
    problems = []
    names = re.findall(r"\{(.*?)\}", text)
    rest = re.sub(r"\{.*?\}", "", text)
    if re.search(r"\d", rest):
        problems.append(f"숫자를 직접 씀: {re.findall(r'[0-9][0-9.,]*', rest)}")
    unknown = [n for n in names if n not in facts]
    if unknown:
        problems.append(f"없는 항목을 씀: {unknown}")
    lost = [n for n in ["판정", "경고 층"] if n not in names]
    if lost:
        problems.append(f"꼭 필요한 항목이 빠짐: {lost}")
    words = [w for w in BANNED if w in rest]
    if words:
        problems.append(f"데이터로 확인하지 못한 표현: {words}")
    if problems:
        return None, problems
    return re.sub(r"\{(.*?)\}", lambda m: str(facts[m[1]]), text), []


def ai_prompt(facts):
    return ("아래는 금속 3D프린팅 벽 하나의 공정 데이터를 코드로 점검한 결과입니다.\n"
            "연구팀이 읽을 요약을 3~4문장으로 써 주세요.\n\n[규칙]\n"
            "- 숫자는 직접 쓰지 말고 {항목 이름}으로만 쓰세요. 예: 경고는 {경고 층}에서 나왔습니다.\n"
            "- {판정}과 {경고 층}은 꼭 넣으세요.\n"
            f"- 다음 표현은 쓰지 마세요: {', '.join(BANNED)}\n"
            "- 원인은 단정하지 말고, 사람이 확인할 것을 한 가지 제안하세요.\n\n[점검 결과]\n"
            + "\n".join(f"- {k}: {v}" for k, v in facts.items()))


# ---------------------------------------------------------------- 6) 한 번에 실행
def run(path, layers, reference=None, out="reports"):
    """파일 하나를 점검하고 그래프와 일지를 저장하기. reference가 없으면 판정 보류"""
    name = os.path.splitext(os.path.basename(path))[0]
    folder = os.path.join(out, name)
    os.makedirs(folder, exist_ok=True)

    df = load(path)
    span = split_layers(df)
    found = check(df, span, layers)
    table = layer_table(df, span)

    serious = [f for f in found if f["정도"] == "중대"]
    limits, outside, alarm = None, [], None
    if serious:
        verdict = "판정 보류 (기록에 중대한 문제가 있음)"
    elif reference is None:
        verdict = "판정 보류 (이 재료의 기준 벽이 없음)"
    else:
        limits = make_limits(reference)
        outside, alarm = judge(table, limits)
        verdict = "경고" if alarm else "경고 없음"

    facts = {"벽 이름": name, "층 수": f"{len(span)}층", "판정": verdict,
             "경고 층": f"{alarm}층" if alarm else "해당 없음",
             "벗어난 층 수": f"{len(outside)}개" if limits else "해당 없음",
             "첫 저항": f"{table['R'].iloc[1]:.4f}Ω (2층)",
             "마지막 저항": f"{table['R'].iloc[-1]:.4f}Ω ({table.index[-1]}층)",
             "기록 주의 건수": f"{sum(f['정도'] == '주의' for f in found)}건"}

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(table.index, table["R"], ".-", color="gray")
    if limits:
        ax.axhspan(*limits, color="tab:green", alpha=0.15, label="Reference range")
        ax.plot(outside, table["R"].loc[outside], "o", color="tab:red", label="Outside")
        if alarm:
            ax.axvline(alarm, color="tab:red", ls="--", label=f"Alarm (layer {alarm})")
        ax.legend()
    ax.set_xlabel("Layer")
    ax.set_ylabel("Voltage / Current (ohm)")
    ax.set_title(name)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "chart.png"), dpi=150)
    plt.close(fig)

    prompt_path = os.path.join(folder, "ai_prompt.txt")
    draft_path = os.path.join(folder, "ai_draft.txt")
    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write(ai_prompt(facts))
    if os.path.exists(draft_path):
        text, problems = fill_ai_text(open(draft_path, encoding="utf-8-sig").read().strip(), facts)
        summary = text or "AI 초안을 사용하지 않음\n" + "\n".join(f"- {p}" for p in problems)
    else:
        problems, summary = [], "AI 초안 없음 (ai_prompt.txt를 AI에 넣고 답을 ai_draft.txt로 저장)"

    lines = [f"# 공정 데이터 점검 일지: {name}", "", "## 판정", "", f"**{verdict}**", ""]
    lines += ["| 항목 | 값 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in facts.items()]
    lines += ["", "![층별 겉보기 저항](chart.png)", "", "## 기록 점검", ""]
    lines += [f"- [{f['정도']}] {f['종류']}: {f['내용']}" for f in found] or ["- 문제 없음"]
    lines += ["", "## 요약 (AI 초안, 숫자는 코드가 입력)", "", summary, "",
              "## 사람이 확인할 것", "", "- [ ] 위 기록 문제의 원인", "- [ ] 경고가 나온 층의 실제 높이",
              "- [ ] AI 요약의 해석이 맞는지"]
    with open(os.path.join(folder, "log.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(folder, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"facts": facts, "checks": found, "outside": outside,
                   "ai_problems": problems}, f, ensure_ascii=False, indent=2)
    print(f"{name}: {verdict}, 경고 층 {facts['경고 층']}, 기록 문제 {len(found)}건 -> {folder}")
    return facts, found
