# E89 MD + ExtraTrees 피처 확장 실험

## 목적

E89 MD의 평일 검증 예측에 ExtraTrees 예측을 20% 섞을 때, ExtraTrees 입력을 기존 35개에서 E89 MD와 같은 48개로 확장한 결과를 비교했다. 비교 기준은 E89 MD 100%, 기존 35피처 ET 혼합, 새 48피처 ET 혼합이며, ET48 단독 결과도 참고로 기록했다.

## 비교 방법과 핵심 결과

월·화·수 하루씩 제외하는 동일한 평일 3-fold OOF 행 120,769개에서 비교했다. 기존 35개 피처 값은 모든 폴드의 학습·검증 행에서 새 48개 입력과 정확히 같았고, 최대 절대 차이는 0이었다. 새 ET는 `absolute_error`, 100트리, `min_samples_leaf=10`, `max_features=0.6`, `random_state=0`으로 학습했다. 메모리 상황에 따라 `n_jobs=1`로 실행했다.

| 조건 | Pooled MAE (초) | Pooled RMSE (초) |
|---|---:|---:|
| E89 MD 100% | 23.207187 | 40.774604 |
| E89 MD 80% + ET35 20% | 23.172723 | 40.663962 |
| E89 MD 80% + ET48 20% | **23.162443** | **40.624379** |
| ET48 단독 (참고) | 23.470767 | 41.769339 |

ET48 혼합의 MAE는 기존 ET35 혼합보다 0.010281초 낮았다. 날짜별로도 세 검증일 모두 기존 혼합보다 낮았으며, 노선별 차이는 일정하지 않았다. ET48 단독은 E89 MD보다 MAE가 높았다. 내부 검증에서 관측한 작은 차이이며 Public 점수 개선을 뜻하지 않는다.

## 결론

이번 3-fold 검증에서 48피처 ET를 E89 MD에 20% 혼합한 값은 기존 35피처 혼합보다 pooled MAE와 RMSE가 조금 낮았다. 다만 차이가 작고 같은 월·화·수 내부 검증을 반복해 사용한 결과이므로 일반화 성능이나 원인을 확정하지 않는다.

상세 조건, 날짜·노선별 결과, 입력 및 검증 한계는 [실험 보고서](E89_ExtraTrees_피처_확장_실험_보고서.md)를 참고한다.

## 파일과 재현

- `run_experiment.py`: E89 MD 피처 정의를 사용해 ET48 3-fold OOF를 준비·학습하고 저장한다. 설정과 행 ID가 일치하는 폴드 체크포인트를 재사용한다.
- `verify_saved_results.py`: 저장된 예측으로 행 정합성, 혼합식, 지표 CSV를 검증한다. 모델 학습은 수행하지 않는다.
- `oof_extratrees_48_features.parquet`, `oof_blend_predictions.parquet`: ET48 OOF와 세 조건의 혼합 예측.
- `summary_metrics.csv`, `daily_metrics.csv`, `route_metrics.csv`: 전체·날짜별·노선별 지표와 기준 대비 변화량.
- `checkpoints/`: 폴드별 ET48 설정, 입력·검증 행 ID, 정답, 예측 체크포인트.

`run_experiment.py` 실행에는 저장소의 `data/final/train.parquet`, `data/final/test.parquet`, E89 MD 입력 코드·OOF (`dayun/e89_extratrees_blend_experiment/`), ET35 입력 OOF (`dayun/extratrees_mae_experiment/oof_criterion_predictions.parquet`) 및 E89 실행 코드가 참조하는 원본 ZIP이 필요하다. 결과 검증만 할 때는 동일 Python 환경에서 `python dayun/extratrees_e89_features_experiment/verify_saved_results.py`를 실행한다.

## 출처

- E89 MD 기준 OOF 및 구현: `dayun/e89_extratrees_blend_experiment/E89_MD_weekday_oof.parquet`, `dayun/e89_extratrees_blend_experiment/run_e89_md_oof.py`
- ET35 기준 OOF 및 구현: `dayun/extratrees_mae_experiment/oof_criterion_predictions.parquet`, `dayun/extratrees_mae_experiment/run_criterion_experiment.py`
- 이번 ET48 구현과 설정·입력 기록: 이 폴더의 `run_experiment.py`, `run_config.json`, `feature_parity.json`
