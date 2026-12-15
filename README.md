# Computer Vision Panorama — 2026-2 Term Project

스마트폰 영상의 특징점 검출, 기술, 매칭, homography 추정 및 영상 합성 비교 실험. 핵심 알고리즘은 NumPy 구현이며 교수님 제공 `extract_frames.py`, `test_pairs.py`는 입력 준비/평가에 사용한다. ChatGPT를 코드 작성·수정 및 보고서 초안에 활용하였으며 촬영, 수동 대응점 지정, Colab 본실험은 학생이 수행하였다.

## 1. 환경 설치
저장소 최상위에서 실행한다 (Python 3, CPU).
```sh
python -m pip install -r panorama_prepare/requirements.txt
python panorama_prepare/smoke_test.py
```

## 2. 저장된 실험 재현
아래 명령은 기존 결과를 덮어쓰지 않고 `reproduced/`에 재현한다. Set 1과 Set 2의 추출 프레임은 이미 포함되어 있다.
```sh
python panorama_prepare/experiments_final.py --experiment all --set1 final_data/set1 --set2 set2_frames --intervals final_data/intervals --checkpoints checkpoints.json --out reproduced
python panorama_prepare/e7_endpoint_eval.py --intervals final_data/intervals --points endpoint_checkpoints.json --out reproduced/E7_endpoint
python panorama_prepare/summarize_results.py reproduced
```
개별 실험은 `--experiment all` 대신 `--experiment E1a`, `E1b`, `E2` ... `E9` 중 하나를 지정한다. E7의 최종 누적 오차는 추가 평가 명령의 `E7_endpoint/stats.csv`를 사용한다. 기본 설정은 seed 42, 특징점 상한 800, 기본 ratio 0.75, RANSAC 500회, tau 3px이다. 실험 조건별 설정은 코드와 CSV를 참조한다.

## 3. 영상에서 프레임을 다시 추출할 때
```sh
python panorama_prepare/prepare_set1.py set1.mp4 --extractor extract_frames.py --data final_data
python extract_frames.py KakaoTalk_20261215_111251727.mp4 --set 2 --out set2_frames
```
수동점 재선택 도구: `python panorama_prepare/make_point_picker.py --data final_data --out checkpoints_tool.html`. 저장된 검증점은 제공된 `checkpoints.json`과 `endpoint_checkpoints.json`에 있다. 영상이나 프레임을 바꾸면 동일한 검증점 좌표를 그대로 사용하지 않는다.

## 4. 데이터와 결과
- `set1.mp4`, `KakaoTalk_20261215_111251727.mp4`: 실험 입력 1920×1080 영상. 휴대폰 원본과 동일한지 촬영자가 확인해야 한다.
- `final_data/set1/`, `set2_frames/`: 공식 추출 프레임, summary.json, manifest.csv.
- `final_data/every5_official/`, `final_data/intervals/`: E7 공식 5간격 추출 및 5/15/30/60 간격 하위 집합. 원본 프레임 0~480을 동일하게 비교한다.
- `checkpoints.json`, `endpoint_checkpoints.json`: 수동 대응점 50쌍 및 독립 끝점 5쌍.
- `results_final/`: E1a~E9 수치/이미지. E4_runs는 반복별 기록. E7_summary는 초기 불안정한 수동 연결 참조 결과이며 최종 누적 오차로 사용하지 않는다. E7_endpoint의 통계 및 per_point.csv가 최종 평가 근거이다. E8의 첫 프레임 기준 합성 실패는 정상적인 기록이며 메모리 보호 한도는 유지했다.
- `results_final/E9/set1_panorama.jpg`: 최종 생성 이미지. Set 2 전체 합성 실패는 실험 결과이다.
- 최종 보고서(PDF)는 검토 및 수정 후 별도로 추가할 예정이다.

## 5. 주요 한계
Set 1 회전량 추정 57.6°는 명시된 60–80°에 2.4° 미달하나 제공 도구 경고는 없었다. 정확한 회전량은 확인되지 않았다. E1a 인접 영상 정답 수는 수동 5점으로 적합한 H 기반 proxy이다. E7 독립 검증점은 좁은 공통 영역 5쌍이며 결과의 일반화에는 한계가 있다. 보고서의 기종/안정화/렌즈/초점·노출/이동 거리는 촬영자가 확인한 사실만 기입한다. 과제 제공 스크립트 및 영상은 수업 제출 목적으로 사용하며 저장소는 비공개 유지 후 교수님에게 필요한 접근 권한을 부여한다.

## 참고문헌
D. G. Lowe, Distinctive Image Features from Scale-Invariant Keypoints, IJCV 60, 91–110 (2004), DOI: 10.1023/B:VISI.0000029664.99615.94. 수업 강의자료 Local Features, Panorama; 교수님 제공 extract_frames.py, test_pairs.py.
