# ET48 leaf=5 시드 평균 선별 실험

## 목적과 설정

ET48 `min_samples_leaf=5`의 세 시드 예측을 같은 비중으로 평균했을 때 기존 시드 0 혼합 예측보다 월요일 내부 검증에서 개선되는지 선별했다. 48개 피처와 기존 prepared cache를 재사용하고, `criterion=absolute_error`, 100트리, `max_features=0.6`, leaf=5를 고정했다. 바뀐 것은 `random_state`(0, 1, 2)뿐이다. 시드 0은 완료된 예측을 재사용하고 시드 1·2만 새로 학습했다.

## 선별 결과

월요일(2024-09-23) 같은 40,085개 행에서 비교했다. ET 예측의 세 시드 평균을 E89 MD 80% + ET 20%로 혼합했다.

| 조건 | 혼합 MAE (초) | 혼합 RMSE (초) | seed 0 혼합 대비 ΔMAE |
|---|---:|---:|---:|
| 시드 0 | 23.380747 | 41.213388 | 기준 |
| 시드 0·1·2 동일 가중 평균 | 23.381658 | 41.223716 | +0.000911 |

평균 후보는 월요일 혼합 MAE가 seed 0보다 낮지 않았고, 사전 확대 기준인 0.005초 개선을 통과하지 못했다. 이에 화·수 폴드로 확대하지 않았다. 이 임계값은 계산 시간을 줄이기 위한 선별 규칙이지 통계적 유의성 기준이 아니다.

완료된 seed 0 전체 OOF에서 기존 혼합 MAE를 다시 계산한 값은 **23.131770초**였다. 월요일 점수와 이 pooled 값을 직접 비교하지 않았다. 전체 시드 평균 OOF는 생성되지 않았으므로, 전체·날짜·노선 점수 기준의 새 후보 추천 여부는 평가할 수 없다. 현재 후보는 기존 seed 0 설정으로 유지한다.

## 한계와 파일

월요일 결과로 후보 확대 여부를 결정했고, 월·화·수 내부 검증은 이전 ET 실험에서도 사용했다. 따라서 월요일 선별 및 반복 내부 검증에 따른 한계가 있으며 Public 점수나 별도 holdout 성능을 뜻하지 않는다. 상세 설정, 저장 예측 검증 및 실행 기록은 [실험 보고서](ET48_시드_평균_실험_보고서.md)를 참고한다.

- `run_seed_experiment.py`: 캐시 검증, 시드 1·2 월요일 순차 학습, 사전 기준에 따른 조건부 확대를 수행한다.
- `verify_seed_results.py`: 저장된 체크포인트·예측·혼합식·입력 정합성을 검증한다. 학습을 수행하지 않는다.
- `checkpoints/`: 시드별 전체 설정, 캐시 지문, 학습·검증 행 ID 및 검증 예측.
- `monday_screening.csv`, `monday_predictions.parquet`, `screening_decision.json`: 월요일 결과 및 확대 결정.
- `run_log.jsonl`: 실행 병렬도와 각 모델의 시작·완료 시각 및 소요 시간.

필요한 입력은 E89 MD OOF (`dayun/e89_extratrees_blend_experiment/E89_MD_weekday_oof.parquet`), ET48 행렬 캐시·피처 목록 (`dayun/extratrees_e89_features_experiment/`), leaf=5 seed 0 OOF·체크포인트 (`dayun/extratrees_leaf_experiment/`), 기존 ET 파라미터 함수 (`dayun/extratrees_mae_experiment/run_criterion_experiment.py`)다. 저장 결과 검증은 `python dayun/extratrees_seed_experiment/verify_seed_results.py`로 실행한다.
