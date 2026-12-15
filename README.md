# 스마트폰 영상을 이용한 파노라마 영상 생성 및 알고리즘 비교

Computer Vision Term Project (2026-2)

## 1. 프로젝트 개요

본 프로젝트는 스마트폰으로 촬영한 영상에서 특징점을 검출하고, 프레임 간 대응 관계를 이용하여 파노라마 영상을 생성하는 것을 목표로 한다.

특징점 검출부터 영상 합성까지의 과정을 NumPy 기반으로 구현하고, 각 단계에서 사용하는 알고리즘과 파라미터에 따라 결과가 어떻게 달라지는지 비교하였다. 또한 카메라를 회전하며 촬영한 영상과 위치를 이동하며 촬영한 영상을 비교하여 Homography를 이용한 영상 합성의 한계를 확인하였다.

## 2. 실험 데이터

iPhone 15로 동일한 장소를 두 가지 방식으로 가로 촬영하였다. 별도의 손떨림 보정은 적용하지 않았다.

과제에서 제시한 촬영 조건은 기본 1× 렌즈 사용, 4K 또는 1080p 해상도, 30 fps, 노출 및 초점(AE/AF) 고정, 촬영 중 렌즈와 줌 변경 금지이다. Set 1은 제자리에서 초당 10° 미만의 속도로 60–80° 회전하는 방식이며, Set 2는 1 m 이내의 물체가 보이는 상태에서 옆으로 2–3 m 이동하는 방식이다.

실제 촬영 영상의 해상도와 프레임 수, 회전량 및 선명도는 프레임 추출 결과를 기준으로 확인하였다.

| 구분 | Set 1 | Set 2 |
| --- | --- | --- |
| 촬영 방식 | 제자리에서 카메라 회전 | 카메라 위치를 이동하며 촬영 |
| 촬영 방향 | 가로 | 가로 |
| 별도 손떨림 보정 | 미적용 | 미적용 |
| 영상 해상도 | 1920 × 1080 | 1920 × 1080 |
| FPS | 29.99 | 29.99 |
| 전체 프레임 수 | 531 | 516 |
| 영상 길이 | 약 17.7초 | 약 17.2초 |
| 기본 실험에 사용한 프레임 수 | 3 | 4 |

교수님께서 제공하신 `extract_frames.py`를 사용하여 프레임을 추출하였다. 프레임 간격 비교 실험에서는 Set 1의 0번부터 480번까지의 프레임을 사용하였다.

## 3. 구현 과정

본 프로젝트에서는 다음과 같은 순서로 파노라마 영상을 생성하였다.

1. 영상에서 프레임 추출
2. Harris 및 SIFT 특징점 검출
3. SIFT Descriptor 생성
4. Nearest Neighbor Matching 및 Ratio Test
5. DLT 및 RANSAC을 이용한 Homography 추정
6. Homography 연결 및 기준 프레임 설정
7. Forward / Inverse Warping
8. Alpha Blending 및 최종 영상 합성

핵심 알고리즘은 NumPy를 기반으로 구현하였으며, 영상 입출력과 시각화에는 OpenCV와 Matplotlib을 사용하였다.

## 4. 실험 구성 및 평가 지표

다음과 같은 실험을 진행하였다. 각 실험의 세부 결과와 비교 이미지는 `results_final/`에 저장하였다.

| 실험 | 비교 내용 | 주요 평가 지표 |
| --- | --- | --- |
| [E1a](results_final/E1a) | Harris와 SIFT 검출기 비교 | 대응점 수, Precision |
| [E1b](results_final/E1b) | SIFT 개선 및 Ablation Study | 변환별 Precision |
| [E2](results_final/E2) | Ratio Test 임계값 비교 | 매칭 수, Inlier Ratio |
| [E3](results_final/E3) | Homography 정규화 및 재추정 | Reprojection Error |
| [E4](results_final/E4) | RANSAC 반복 횟수 및 임계값 | Inlier Ratio, 오차, 분산 |
| [E5](results_final/E5) | Warping 및 보간 방식 비교 | Hole 수, 결과 영상 |
| [E6](results_final/E6) | Blending Band 크기 비교 | 경계 및 Ghosting |
| [E7](results_final/E7_endpoint) | 프레임 추출 간격 비교 | 평균 Inlier 수, 누적 오차 |
| [E8](results_final/E8) | 기준 프레임에 따른 결과 비교 | Canvas 면적, 영상 변형 |
| [E9](results_final/E9) | 카메라 회전과 위치 이동 비교 | 정합 결과, 합성 실패 원인 |

E3와 E7 등의 정합 오차를 평가하기 위해 영상에서 대응점을 직접 선택하였다. 선택한 좌표는 `checkpoints.json`과 `endpoint_checkpoints.json`에 저장하였다.

## 5. 주요 결과 요약

SIFT Descriptor 개선 실험에서는 크기와 회전 변환 6개 조건의 평균 Precision이 42.53%에서 57.09%로 향상되었다. 다만 3배 축소 조건에서는 올바른 대응점을 찾지 못하였다.

Ratio Test 비교 결과, 0.6에서는 대응점이 부족하여 Homography를 추정하지 못하였고, 0.75에서는 두 프레임 쌍 모두 정합에 성공하였다. 따라서 이후 실험에서는 기본 Ratio를 0.75로 설정하였다.

### 프레임 간격 비교 (E7)

| 프레임 간격 | 프레임 쌍 수 | 평균 Inlier 수 | 마지막 프레임 평균 오차 (px) |
| ---: | ---: | ---: | ---: |
| 5 | 96 | 239.99 | 6.94 |
| 15 | 32 | 191.66 | 7.06 |
| 30 | 16 | 140.88 | 6.02 |
| 60 | 8 | 78.50 | 11.54 |

프레임 간격이 커질수록 평균 Inlier 수가 감소하였다. 그러나 간격이 가장 작은 경우가 항상 오차가 가장 작은 것은 아니었으며, 이번 영상에서는 30프레임 간격에서 가장 낮은 평균 오차를 보였다.

![프레임 간격별 비교](results_final/E7_endpoint/comparison.png)

### 기준 프레임 비교 (E8)

첫 번째 프레임을 기준으로 설정했을 때 예상 Canvas 크기가 11,990 × 5,692로 증가하여 합성 크기 제한을 초과하였다. 중간 프레임을 기준으로 설정했을 때는 3,506 × 1,194로 감소하였으며, 정상적으로 합성할 수 있었다. Canvas 면적은 약 93.87% 감소하였다.

### 최종 파노라마 및 합성 한계 (E9)

Set 1에서는 전체 파노라마 영상을 생성할 수 있었다.

![Set 1 파노라마 결과](results_final/E9/set1_panorama.jpg)

반면 Set 2에서는 일부 프레임의 정합에 실패하였으며, 합성된 영상에서도 큰 변형이 나타났다. 카메라 위치가 바뀌면서 발생하는 Parallax와 반복적인 계단 구조에서의 대응점 부족이 영향을 주었을 것으로 판단하였다.

Set 1의 회전량 추정값은 57.6°로 과제에서 제시한 60–80°보다 작았다. 또한 E1a 인접 프레임의 정답 판정은 수동 대응점으로 추정한 Homography를 기준으로 하였고, E7의 최종 오차는 시작 및 끝 프레임에서 선택한 5쌍의 대응점을 기준으로 계산하였다. 따라서 결과를 다른 촬영 환경에 그대로 일반화하기에는 한계가 있다.

## 6. 실행 방법 및 재현 절차

### 환경 설정

저장소를 clone한다.

```bash
git clone https://github.com/yelin0342-a11y/Computer-Vision-Panorama.git
cd Computer-Vision-Panorama
```

필요한 라이브러리를 설치하고 기본 동작을 확인한다.

```bash
python -m pip install -r panorama_prepare/requirements.txt
python panorama_prepare/smoke_test.py
```

### 전체 실험 실행

추출된 프레임과 수동 대응점 파일을 포함하였으므로 다시 촬영하거나 좌표를 선택하지 않아도 실험을 실행할 수 있다. 재현한 결과는 기존 결과와 구분하기 위해 `reproduced/`에 저장한다.

```bash
python panorama_prepare/experiments_final.py --experiment all --set1 final_data/set1 --set2 set2_frames --intervals final_data/intervals --checkpoints checkpoints.json --out reproduced
python panorama_prepare/e7_endpoint_eval.py --intervals final_data/intervals --points endpoint_checkpoints.json --out reproduced/E7_endpoint
python panorama_prepare/summarize_results.py reproduced
```

개별 실험을 실행하려면 `--experiment all` 대신 `--experiment E1a`, `E1b`, `E2`부터 `E9` 중 하나를 지정한다.

기본 설정은 seed 42, 최대 특징점 수 800, Ratio 0.75, RANSAC 500회, 임계값 3px이다. 실험에 따라 해당 설정을 변경하였다.

E7의 최종 누적 오차는 `E7_endpoint/stats.csv`를 사용한다. 초기 수동 Homography 연결 결과인 `E7_summary`는 참조 변환이 불안정하여 최종 평가에서 제외하였다.

### 영상에서 프레임을 다시 추출하는 경우

```bash
python panorama_prepare/prepare_set1.py set1.mp4 --extractor extract_frames.py --data final_data
python extract_frames.py KakaoTalk_20261215_111251727.mp4 --set 2 --out set2_frames
```

수동 대응점을 다시 선택할 경우 다음 명령을 실행한다. 입력 영상이나 프레임이 변경되면 기존 대응점 좌표를 그대로 사용하지 않는다.

```bash
python panorama_prepare/make_point_picker.py --data final_data --out checkpoints_tool.html
```

## 7. 파일 구성

```text
Computer-Vision-Panorama/
├── README.md
├── extract_frames.py
├── test_pairs.py
├── set1.mp4
├── KakaoTalk_20261215_111251727.mp4
├── checkpoints.json
├── endpoint_checkpoints.json
├── final_data/
│   ├── set1/
│   ├── every5_official/
│   └── intervals/
├── set2_frames/
├── panorama_prepare/
│   ├── panorama.py
│   ├── experiments_final.py
│   ├── e7_endpoint_eval.py
│   ├── prepare_set1.py
│   ├── make_point_picker.py
│   ├── smoke_test.py
│   ├── summarize_results.py
│   ├── test_pairs.py
│   └── requirements.txt
└── results_final/
    ├── E1a/ ~ E9/
    ├── E4_runs/
    ├── E7_summary/
    └── E7_endpoint/
```

각 파일의 역할은 다음과 같다.

- `panorama.py`: 특징점 검출, 매칭, Homography 추정, Warping 및 Blending 구현
- `experiments_final.py`: E1a~E9 전체 실험 코드
- `e7_endpoint_eval.py`: E7 시작·끝 프레임 대응점 기반 추가 평가
- `final_data/`, `set2_frames/`: 추출 프레임과 추출 정보
- `results_final/`: 실험별 통계(CSV, JSON), 비교 그래프 및 합성 영상

## 8. 실행 환경

본 프로젝트는 Google Colab의 CPU 환경에서 실행하였다.

사용한 주요 라이브러리는 다음과 같다.

- NumPy
- OpenCV
- Matplotlib

코드 작성 및 수정, 오류 원인 분석과 보고서 초안 작성 과정에서 ChatGPT를 활용하였다. 촬영한 영상과 직접 선택한 대응점을 사용하여 실험을 진행하였으며, AI 활용 과정 및 수정 내용은 보고서에 정리하였다.

## 9. 참고문헌

- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," International Journal of Computer Vision, 60, 91–110 (2004). https://doi.org/10.1023/B:VISI.0000029664.99615.94
- 컴퓨터비전 강의자료 (Local Features, Panorama)
- 과제 제공 코드: `extract_frames.py`, `test_pairs.py`

## 10. 작성자

인공지능공학과 12236638 김예린
