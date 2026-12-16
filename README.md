# 스마트폰 영상 기반 파노라마 합성 및 알고리즘 비교

2026-2 컴퓨터비전 텀프로젝트　·　인공지능공학과 12236638 김예린

같은 계단에서 카메라를 제자리에서 돌린 영상과 옆으로 이동하며 찍은 영상을 비교했다. 특징점 검출부터 영상 합성까지 NumPy로 구현하고, 각 단계의 선택에 따라 정확한 매칭 수와 정합 오차가 어떻게 달라지는지 측정했다.

![세 프레임을 가운데 장에 맞춘 파노라마](results_final/E9/set1_panorama.jpg)

[보고서 인쇄용 원고](report.html) · [전체 실험 결과](results_final) · [구현 코드](panorama_prepare/panorama.py) · [재현 검증 결과](analysis/verification.txt)

보고서 원고는 저장소를 내려받은 뒤 최상위의 `report.html`을 브라우저로 열면 그림과 표를 함께 볼 수 있다. 제출용 PDF는 별도로 제공한다.

## 주요 결과

- 가운데 프레임에 세 장을 맞추자 예상 캔버스 면적이 68,247,080px에서 4,186,164px로 93.87% 줄었다.
- 같은 구간을 30프레임마다 연결했을 때 독립적으로 고른 끝점 5쌍의 평균 오차가 6.19px로 가장 작았다.
- Set 1의 두 인접 쌍에서 정규화 후 전체 inlier로 재추정한 수동점 오차는 평균 9.40px였다.

## 파노라마 합성 파이프라인

1. 제공 스크립트로 프레임을 추출하고 Harris와 3옥타브 DoG를 비교했다.
2. 주방향에 맞춘 16×16 격자에서 128차원 기술자를 만들고 최근접 거리 비율을 적용했다.
3. 정규화 DLT와 RANSAC으로 인접 프레임 쌍마다 호모그래피(H)를 구했다. 표본의 공선성과 H의 조건수를 확인하고 한 좌표당 한 표만 허용했다.
4. 가운데 장을 기준으로 왼쪽은 순변환, 오른쪽은 역변환을 곱했다. 투영 분모를 검사한 뒤 역방향 양선형 보간과 전체 겹침 폭의 선형 혼합을 사용했다.


## 실행 방법

Python 3.12.16, CPU에서 검증했다. 저장소 최상위에서 실행한다. 영상 재추출 없이 저장된 프레임을 사용한다.

```bash
python -m pip install -r requirements.txt
python panorama_prepare/smoke_test.py
python reproduce.py --experiment all
python compare.py
python diagnostics.py
python analysis/check_results.py
```

`compare.py`는 새로 생성한 14개 CSV의 470행을 저장된 결과와 비교한다. 수치 비교 허용 오차는 절대 1e-6, 상대 1e-9다. 실행 예외가 없더라도 특정 영상의 정합 실패는 해당 실험 통계에 남는다.

개별 실험은 한 번에 하나씩 선택한다.

```bash
python reproduce.py --experiment E7
```

`--experiment`에는 E1a, E1b, E2, E3, E4, E5, E6, E7, E8, E9 또는 all을 넣는다. 출력은 각각 `reproduced/E7/`, `reproduced/all/`처럼 구분된다. 같은 실험을 다시 실행할 때는 기존 결과를 보존하기 위해 `--out rerun2`와 같이 다른 폴더를 지정한다. 전체 재실행 비교는 `python compare.py rerun2/all`로 가능하다.

`python diagnostics.py`는 보고서에 사용한 E6 경계 양옆의 색 차이, E7 수동 참조의 투영 분모와 E8 축소 출력, E9의 기존·중간·최종 모델을 기록한다. [산술 및 기하 검증](analysis/recalculation.txt)도 별도로 수행했다. [측정 결과](analysis/diagnostics.txt)

## 실험별 자료

| 실험 | 비교 내용 | 관찰 |
|---|---|---|
| [E1a](results_final/E1a/stats.csv) | Harris와 DoG | 1.5배 축소에서 각각 3개, 2개 정답. 실제 인접 쌍은 수동 H로 근사 평가 |
| [E1b](results_final/E1b/stats.csv) | 스케일, 가우시안 가중치, 절단의 추가와 제거 | 평균 정밀도 42.53% → 57.09%, 평균 정답 수 58.50 → 57.83 |
| [E2](results_final/E2/stats.csv) | ratio off, 0.6, 0.75, 0.9 | 0.75에서 두 쌍 평균 inlier 비율 65.77% |
| [E3](results_final/E3/stats.csv) | 정규화와 전체 inlier 재추정 | 첫 쌍 오차 12.208 → 10.144px, 둘째 쌍 8.621 → 8.657px |
| [E4](results_final/E4/stats.csv) | 반복 횟수 3종 × 임계값 3종 | [반복 기록 180개](results_final/E4_runs/stats.csv)로 모집단 분산 계산 |
| [E5](results_final/E5) | 순·역방향과 두 보간법 | 역방향 유효 영역에서 두 역방향 방식의 빈 픽셀은 모두 0개 |
| [E6](results_final/E6/observations.md) | 0, 10, 50, 200px, 전체 폭 | 경계 양옆 평균 절대차 26.23 → 5.73. 이중 윤곽은 별도로 관찰 |
| [E7](results_final/E7_endpoint/stats.csv) | 5, 15, 30, 60프레임 | 평균 끝점 오차 7.13, 7.10, 6.19, 11.51px |
| [E8](results_final/E8/stats.csv) | 첫 장과 가운데 장 | 첫 장은 2천만 픽셀 한도를 넘어 축소 미리보기 생성, 가운데 장은 3,506×1,194 |
| [E9](results_final/E9/stats.csv) | 제자리 회전과 측방 이동 | [실제 대응](results_final/E9/set2_pair_0.jpg) · [세 가지 추정 결과](analysis/E9_models.json) |

### E7의 오차를 읽는 방법

![프레임 간격과 끝점 오차](results_final/E7_endpoint/comparison.png)

[인접 쌍 기록](results_final/E7/stats.csv)은 152쌍의 매칭과 네 간격의 초기 요약을 담고 있다. [초기 참조](results_final/E7_summary/stats.csv)는 수동 H를 연쇄 적용한 가상점의 투영이 불안정했다. 최종 평가는 [0번과 480번에서 선택한 다섯 점](endpoint_checkpoints.json)을 사용해 처음에서 끝 방향으로 측정했다. [점별 예측과 실제 위치](results_final/E7_endpoint/per_point.csv)를 함께 제공한다. E7과 all 실행은 두 평가를 모두 수행한다.

### E8과 E9의 정합 진단

첫 장 기준의 캔버스는 11,990×5,692로 원크기 생성 한도인 2천만 픽셀을 넘었다. [출력 좌표를 1/8로 줄인 미리보기](analysis/ref0_preview.jpg)에서는 끝 장의 확대가 두드러진다. 가운데 장 기준 파노라마는 원크기로 저장했다.

Set 2는 깊이가 다른 구조물이 있을 때 단일 H가 어디서 깨지는지 살피기 위한 영상이다. 첫 쌍의 이전 모델은 rank 1이고 후보 8개 중 7개가 (903, 378)에 몰렸다. 표본에서 양쪽 네 좌표와 rank 3을 확인해도 재적합 후 7·6·5개가 남았고 세 모델 모두 영상 안에서 분모가 0이 됐다. 첫 쌍의 7표는 목적지 두 곳만 지지했다.

최종 코드는 두 영상 모두에서 중복 좌표의 투표를 제한한다. Set 2는 4·5·5개가 남았지만 세 쌍 모두 투영 특이점이 있어 워핑을 제외했다. 반복 무늬에 따른 오대응과 측방 이동에 따른 시차가 모두 영향을 줄 수 있다. 이번 결과에서 두 요인의 영향은 각각 정량화하기 어려웠다. [기존 1→2](analysis/legacy_set2_stitch_pair_1.jpg)와 [기존 2→3](analysis/legacy_set2_stitch_pair_2.jpg)은 분모 검사 전 왜곡 사례다.

## 영상 촬영 조건 및 프레임 추출

iPhone 15 기본 모델로 동일한 계단을 가로 1080p, 30fps로 촬영했다. 별도 손떨림 보정이나 후처리는 하지 않았다. 두 입력 파일은 HEVC 영상이며 평균 29.99fps다. 기본 안정화와 렌즈·줌 유지, AE/AF 잠금, 물리적 거리는 파일에서 확인하기 어려웠다.

| 입력 | 길이 / 전체 | 추출한 원본 번호 | 추출 기록 |
|---|---|---|---|
| [Set 1](set1.mp4) | 17.70초 / 531 | 6, 224, 500 | [summary](final_data/set1/summary.json) |
| [Set 2](KakaoTalk_20261215_111251727.mp4) | 17.20초 / 516 | 0, 228, 352, 504 | [summary](set2_frames/summary.json) |

[ffprobe 및 재추출 대조](analysis/extraction.txt)에서 선택 번호와 요약값은 일치했다. 다시 디코딩한 JPEG 일부에는 미세한 픽셀 차이가 있어 통계 재현에는 저장된 프레임을 사용한다.

제공 스크립트의 가정 화각은 70°다. Set 1의 최대 속도는 4.77°/s, 회전 추정값은 57.6°로 과제 범위 60~80°보다 2.4° 작았다. 두 입력 모두 자동 경고는 없었다. 각도 경고는 40° 미만 또는 90° 초과에서 발생한다. [별도 회전 검산](analysis/rotation_crosscheck.json)은 화각 70°와 순수 회전을 가정한 yaw 63.39~64.09°다. 실제 각도를 확정할 수 없다. 재실행은 `python analysis/verify_camera_rotation.py --out rotation_check.json`으로 가능하다. 이 검산에서만 참조용 OpenCV SIFT와 H 추정을 호출한다.

영상에서 다시 추출하려면 별도 출력 위치를 사용한다. OpenCV 버전에 따라 선택 인덱스가 달라질 수 있어 먼저 summary를 대조한다.

```bash
python panorama_prepare/prepare_set1.py set1.mp4 --extractor extract_frames.py --data reextracted/set1_data
python extract_frames.py KakaoTalk_20261215_111251727.mp4 --set 2 --out reextracted/set2
```

[수동 검증점](checkpoints.json)은 Set 1 인접 두 쌍에서 고른 10쌍과 E7의 초기 참조 40쌍이다. [5프레임 간격 공식 추출본](final_data/every5_official)에서 [E7 공통 구간](final_data/intervals)을 구성했다.

## 검증 범위

전체 실행과 열 가지 개별 실행의 14개 표 470행을 대조했다. E4는 seed 42~51로 조건별 10회씩 총 180회 실행했다. E6 수치는 저장한 JPEG의 동일한 두 열에서 구했다. E5 순방향 양선형의 예시 JPEG는 원래 저장한 그림을 유지했다. 재실행에서도 두 쌍의 빈 픽셀 수는 91,566과 28,508로 같았다. 출력 이미지의 픽셀은 부동소수점 연산과 JPEG 인코딩에 따라 조금 달라질 수 있다.

## 구현과 참고 자료

[panorama.py](panorama_prepare/panorama.py)의 harris, dog, describe, match, dlt, ransac, chain, warp, blend가 각 단계를 담당한다. 기본 설정은 특징점 상한 800, ratio 0.75, RANSAC 500회, τ=3px, seed 42다. E4는 42~51을 사용한다. OpenCV는 핵심 구현에서 입출력, 색 변환, 선 그리기에 사용했다. pandas와 matplotlib은 결과 정리와 그래프에 사용했다.

- 컴퓨터비전 강의자료 Local Features, Panorama 및 과제 제공 [extract_frames.py](extract_frames.py), [test_pairs.py](test_pairs.py)
- D. G. Lowe (2004), [Distinctive Image Features from Scale-Invariant Keypoints](https://doi.org/10.1023/B:VISI.0000029664.99615.94), IJCV 60, 91–110.
- ChatGPT를 활용한 코드 초안, 기준 수정 및 검증 과정은 보고서 10쪽에 정리했다.

## 작성자

인하대학교 인공지능공학과 12236638 김예린 · 2026학년도 2학기 컴퓨터비전
