# GPS Pipeline

GPS 데이터는 측위 오차, 불규칙한 샘플링, 순간적인 위치 튐 등 다양한 노이즈를 포함합니다.

따라서 GPS 데이터를 분석에 활용하기 위해서는 적절한 전처리와 오차 보정 과정이 필요합니다.

본 프로젝트는 Google Maps Timeline 데이터를 입력으로 받아 원시 위치 데이터를 분석 가능한 형태로 변환하는 GPS 데이터 처리 파이프라인입니다.

파이프라인은 다음 과정을 포함합니다.

- ST-DBSCAN 기반 위치 상태 분류 (`stay`, `movement`, `removed`)
- OpenStreetMap 도로 네트워크 기반 Viterbi Map Matching
- 최단 도로 경로 보간 및 GPS 궤적 재구성

## Pipeline Overview

![GPS Pipeline Architecture](https://d2r1gdcfo42wlx.cloudfront.net/articles/GPS-pipeline-journey/photos/gps-pipeline-architecture.webp)

전체 데이터 처리 과정은 다음과 같습니다.

```text
Google Timeline JSON
        ↓
스트리밍 데이터 추출 및 표준화
        ↓
분석 시간 범위 필터링
        ↓
ST-DBSCAN 기반 상태 분류
(stay / movement / removed)
        ↓
OpenStreetMap 도로망 로드 및 좌표 투영
        ↓
이동 위치의 Map Matching 후보점 생성
        ↓
Viterbi 기반 Map Matching
        ↓
최단 도로 경로 보간
        ↓
보정된 GPS 궤적 조립
```

Google Timeline JSON에서 GPS 위치를 스트리밍 방식으로 추출하고 표준화한 뒤, 분석할 시간 범위의 데이터를 선택합니다.

ST-DBSCAN으로 공간적·시간적 밀집도를 분석하여 각 GPS point에 `stay`(체류), `movement`(이동), `removed`(제거) 상태를 부여합니다. 같은 체류 클러스터 사이에 나타나는 일시적인 이동 구간은 위치 튐(Sudden Position Jump)으로 판단해 `removed`로 표시합니다.

OpenStreetMap에서 도로 네트워크를 불러온 다음 GPS 위치와 도로망을 동일한 평면 좌표계로 투영합니다. `movement` 상태의 위치에 대해서만 주변 도로 후보점을 생성하고, 관측 위치와 후보점 사이의 거리 및 후보점 간 도로 경로를 고려하는 Viterbi 알고리즘으로 Map Matching을 수행합니다.

매칭된 연속 위치 사이의 최단 도로 경로를 탐색하고, 경로상의 노드를 시간 정보와 함께 보간합니다. 마지막으로 체류 위치의 원본 좌표, Map Matching으로 보정한 이동 위치, 보간된 경로점을 결합해 최종 GPS 궤적을 생성합니다. `removed` 상태의 위치는 최종 결과에서 제외합니다.

## Tech Stack

### Language & Data Processing

- Python 3.12
- Polars — GPS 데이터 처리 및 CSV 배치 입출력
- ijson — Google Timeline JSON 스트리밍 파싱
- Pydantic — 단계별 데이터 스키마 검증

### Geospatial & Graph Processing

- OSMnx — OpenStreetMap 도로 네트워크 수집 및 전처리
- GeoPandas, Shapely — 공간 데이터 및 도로 geometry 연산
- PyProj — 좌표계 변환
- NetworkX — 도로 네트워크 최단경로 탐색

### Numerical Analysis & Visualization

- NumPy — Map Matching 확률 및 행렬 연산
- Matplotlib — GPS 경로·클러스터링 결과 시각화 및 애니메이션

### Development

- Git

## Google Timeline 데이터 준비

이 프로젝트는 Google Maps 타임라인 데이터를 입력으로 사용합니다.

Google 공식 안내 문서는 아래 링크에서 확인할 수 있습니다.

- [Google Maps 타임라인 관리 및 데이터 내보내기 공식 문서](https://support.google.com/maps/answer/6258979?hl=ko&co=GENIE.Platform%3DAndroid)

### 타임라인 데이터 내보내기

1. Android 휴대전화 또는 태블릿에서 **설정 앱**을 엽니다.
2. **위치 → 위치 서비스 → 타임라인**으로 이동합니다.
3. **타임라인 데이터 내보내기**를 탭합니다.
4. **계속**을 탭합니다.
5. 데이터를 저장할 위치를 선택합니다.
6. **저장**을 탭합니다.

내보내기가 완료되면 **'내보내기 완료'** 팝업이 표시됩니다.

이때 데이터가 이메일로 전송되거나 별도의 Google 서비스에 업로드되는 것이 아니라, **5번에서 직접 선택한 휴대전화의 저장 위치에 파일이 생성됩니다.**

따라서 내보내기가 완료된 후 Android의 **파일 앱**을 열어 저장할 때 선택했던 폴더로 이동하면 내보낸 Timeline JSON 파일을 확인할 수 있습니다.

### 프로젝트에 데이터 배치

내보낸 타임라인 JSON 파일을 PC로 옮긴 뒤 프로젝트의 `data` 디렉터리에 다음과 같이 배치합니다.

```text
data/
└── timeline.json
```


## Getting Started

### 1. Repository 준비

프로젝트 디렉터리로 이동합니다.

```bash
cd gps-pipe
```

### 2. Python 가상환경 생성

Python 3.12를 기준으로 가상환경을 생성합니다.

```bash
python3.12 -m venv .venv
```

가상환경을 활성화합니다.

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### 3. Dependencies 설치

```bash
python -m pip install -r requirements.txt
```

프로젝트의 `modules` package를 현재 가상환경에서 사용할 수 있도록 editable mode로 설치합니다.

```bash
python -m pip install -e .
```

### 4. 입력 데이터 확인

위의 [Google Timeline 데이터 준비](#google-timeline-데이터-준비) 안내에 따라 `data/timeline.json` 파일을 배치합니다.

### 5. Pipeline 실행

```bash
python main.py
```

파이프라인을 실행하면 Google Timeline JSON에서 위치 데이터를 추출·표준화한 뒤, ST-DBSCAN 상태 분류, Viterbi Map Matching, 최단경로 보간을 순차적으로 수행합니다. 각 단계의 결과는 CSV 파일로 저장합니다.

### 6. Exploration 실행

각 알고리즘의 동작과 중간 결과는 `explorations/`의 실험 스크립트로 확인할 수 있습니다.

ST-DBSCAN으로 분류한 `stay`, `movement`, `removed` 상태를 시각화하려면 다음과 같이 실행합니다.

```bash
python explorations/dbscan/03_st_dbscan.py
```

