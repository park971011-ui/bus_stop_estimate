# E89 MD 48피처 ExtraTrees leaf 크기 비교

## 목적과 비교 절차

48개 피처를 쓰는 `absolute_error` ExtraTrees에서 `min_samples_leaf` 5, 10, 20을 비교했다. leaf=10 예측과 E89 MD OOF는 저장된 결과를 재사용했다. 월요일(2024-09-23) 폴드에서 leaf=5와 20을 먼저 비교하고, leaf=10보다 혼합 MAE가 최소 0.005초 낮은 후보 중 가장 낮은 하나만 화·수로 확대했다. 이 기준은 계산 시간을 줄이기 위한 선별 규칙이며 통계적 유의성 기준이 아니다.

## 핵심 결과

월요일 검증 MAE는 leaf=10 혼합 23.421506초, leaf=5 혼합 23.380747초, leaf=20 혼합 23.478983초였다. leaf=5는 월요일 leaf=10보다 0.040759초 낮아 사전 규칙을 통과했고, 유일한 통과 후보여서 전체 3-fold로 확대했다. 월요일 점수는 pooled 기준 점수와 직접 비교하지 않았다.

| 전체 3-fold 조건 | MAE (초) | RMSE (초) | leaf=10 대비 ΔMAE |
|---|---:|---:|---:|
| E89 MD 80% + ET48 leaf=10 20% | 23.162443 | 40.624379 | 기준 |
| E89 MD 80% + ET48 leaf=5 20% | **23.131770** | **40.451528** | **-0.030673** |

세 검증 날짜와 다섯 노선 모두 leaf=5 혼합 MAE가 leaf=10보다 낮았습니다. 기존 월·화·수 내부 검증을 반복 사용한 결과로, Public 점수 개선이나 통계적 유의성을 뜻하지 않습니다.

## 결론

이번 고정 설정에서는 leaf=5의 80:20 혼합이 leaf=10보다 pooled MAE와 RMSE가 낮았습니다. 전체 pooled MAE 차이는 0.030673초이며 작은 내부 검증 차이입니다. 월요일에서 후보를 선택한 뒤 같은 검증 체계의 화·수 결과까지 확인했으므로, 성능 일반화는 별도 데이터로 검증되지 않았습니다.

날짜·노선별 수치, 설정 및 검증 한계는 [상세 보고서](E89_ExtraTrees_leaf_크기_실험_보고서.md)에 있습니다.

## 파일과 실행

- `run_leaf_experiment.py`: 검증된 48피처 행렬 캐시를 읽고 월요일 후보를 순차 학습한 뒤, 선별 규칙을 통과한 후보 하나만 나머지 폴드로 확장한다. 설정과 행이 일치하는 체크포인트는 재사용한다.
- `verify_leaf_results.py`: 캐시, 체크포인트, 행·정답 정합성, 혼합식과 지표 CSV를 저장값에서 검증한다. 모델 학습을 수행하지 않는다.
- `checkpoints/`: leaf와 전체 모델 설정, 피처 순서, 폴드 행·정답 메타데이터 및 예측.
- `monday_screening.csv`, `screening_decision.json`, `run_log.jsonl`: 월요일 후보 비교, 사전 선별 결정, 모델별 시작·완료 기록.
- `full_oof_predictions.parquet`, `summary_metrics.csv`, `daily_metrics.csv`, `route_metrics.csv`: 최종 leaf=10 대 leaf=5 혼합 예측과 전체·날짜·노선별 지표.

학습에는 저장소의 `dayun/extratrees_e89_features_experiment/prepared_features/weekday_48f_<date>.npz`, leaf=10 ET48 체크포인트·OOF·혼합 OOF, `dayun/e89_extratrees_blend_experiment/E89_MD_weekday_oof.parquet`, 그리고 ET35 코드의 ExtraTrees 설정 함수가 필요하다. 검산은 `python dayun/extratrees_leaf_experiment/verify_leaf_results.py`로 실행한다.

## 출처

- E89 MD OOF: `dayun/e89_extratrees_blend_experiment/E89_MD_weekday_oof.parquet`
- leaf=10 ET48 예측·체크포인트·캐시: `dayun/extratrees_e89_features_experiment/oof_extratrees_48_features.parquet`, `dayun/extratrees_e89_features_experiment/checkpoints/`, `dayun/extratrees_e89_features_experiment/prepared_features/`
- ET48 구현 및 피처 목록: `dayun/extratrees_e89_features_experiment/run_experiment.py`, `dayun/extratrees_e89_features_experiment/run_config.json`
- 이번 leaf 비교: 이 폴더의 `run_leaf_experiment.py`, `run_config.json`, `run_log.jsonl`
