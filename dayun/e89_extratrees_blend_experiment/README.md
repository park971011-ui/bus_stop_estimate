# E89 MD + ExtraTrees 혼합 실험

## 목적

E56 평일 검증에서 사용한 `absolute_error` ExtraTrees가 E89 MD 평일 기준 예측의 오차를 보완하는지 저장 OOF 예측으로 비교했다. ExtraTrees는 기존 100트리·35개 피처 예측을 재사용했다.

## 비교 기준과 방법

기준은 Public MAE 24.098을 기록한 E89 MD 구성의 **평일 날짜별 내부 검증 예측**이다. 기준 예측은 아래처럼 전체 날짜 모델 조합과 평일 전용 LightGBM을 50:50으로 섞는다.

기준은 `lp_min`, `lp_tod`, `lp_D`를 포함하는 E89 MD다. `lp_D`만 더한 E89 D, E67/E56의 기존 OOF, E67 평일 예측으로 만든 E101 결과는 이번 기준으로 사용하지 않았다.

```text
E89 MD = 0.5 × (0.8 × 전체 날짜 LightGBM + 0.2 × 전체 날짜 CatBoost)
         + 0.5 × 평일 전용 LightGBM
```

월·화·수 날짜를 하나씩 검증 fold로 두고, E89 MD OOF를 새로 생성한 뒤 저장된 ExtraTrees OOF와 `row_id`로 맞췄다. 평가 점수는 세 날짜의 120,769개 검증 행을 합친 Pooled MAE·RMSE이며 Public 점수가 아니다.

## 핵심 결과

| 조건 | Pooled MAE (초) | 기준 대비 MAE (초) | Pooled RMSE (초) | 기준 대비 RMSE (초) |
|---|---:|---:|---:|---:|
| E89 MD 100% | 23.207187 | 0.000000 | 40.774604 | 0.000000 |
| E89 MD 90% + ExtraTrees 10% | 23.182436 | -0.024751 | 40.693897 | -0.080708 |
| E89 MD 80% + ExtraTrees 20% | 23.172723 | -0.034464 | 40.663962 | -0.110642 |

이번 내부 검증에서는 두 혼합 조건 모두 기준보다 MAE와 RMSE가 낮았다. 20% 혼합의 MAE 개선은 약 0.0345초로 작다. 이 결과는 Public MAE 개선을 뜻하지 않으며 혼합 예측의 Public 점수는 확인하지 않았다.

E91/E92 보관 CV 표의 E89 MD 기준 MAE는 23.206763567초(표시값 23.2068초)다. 새로 생성한 OOF의 MAE는 23.207187263초로, 보관된 정밀값보다 0.000423695초 높다. ZIP에는 당시의 행별 OOF와 라이브러리 버전이 없어 작은 차이의 구체적인 원인을 특정할 수 없으므로 재현값을 그대로 사용했다.

날짜별·노선별 조건 전체 결과와 한계는 [상세 보고서](E89_ExtraTrees_혼합_실험_보고서.md)를 참조한다.

## 기존 구현 활용과 이번 비교

- **기존 구현 활용:** E89 MD의 E79 기반 피처·전처리·모델 설정, E87 LP 구간 중앙값 피처, E91/E92의 월·화·수 날짜별 fold 구조를 활용했다. ExtraTrees 예측은 `../extratrees_mae_experiment/oof_criterion_predictions.parquet`의 `absolute_error`, 100트리 결과를 사용했다.
- **이번 비교 작업:** E89 MD 전체 날짜 LightGBM·CatBoost와 평일 LightGBM 기준 OOF를 fold별로 생성하고, 기준 100%·90:10·80:20 세 조건의 전체·날짜별·노선별 지표를 계산했다. E91/E92의 추가 피처와 candidate 모델은 비교에 포함하지 않았다.

## 파일과 재현 방법

- 실행 스크립트: `run_e89_md_oof.py`
- 설정·입력 기록: `run_config.json`
- 모델별 체크포인트: `checkpoints/`
- E89 MD 기준 OOF: `E89_MD_weekday_oof.parquet`
- 혼합 비교 OOF: `oof_blend_predictions.parquet`
- 결과표: `summary_metrics.csv`, `daily_metrics.csv`, `route_metrics.csv`
- 참고 MAE 대조: `reference_mae_comparison.csv`, `e89_md_mae_check.json`
- 입력·행 정합성 및 체크포인트 검증 기록: `input_validation.json`

저장소 루트에서 실행한다.

```bash
python dayun/e89_extratrees_blend_experiment/run_e89_md_oof.py
```

필요 입력은 `data/final/train.parquet`, 피처 구조 구성에 쓰이는 `data/final/test.parquet`, E89/E91/E92 원본 코드가 담긴 `bus_stop_estimate-juwon(1).zip`, 그리고 기존 ExtraTrees OOF다. 검증 행의 예측은 학습 데이터에서 날짜별 fold를 제외해 생성한다. 체크포인트는 모델 설정·피처·학습 행·검증 행 ID가 일치할 때 재사용한다.

## 출처

- E89 MD 구현: `../../bus_stop_estimate-juwon(1).zip` 내부 `scripts/E89_wd_lp.py`, `scripts/E79_cross_wd.py`, `scripts/lp_dwell.py`
- 날짜별 기준 CV 참고치 및 fold 방식: 같은 ZIP 내부 `scripts/E91_turn_prev_seq_skips.py`, `scripts/E92_next_seq_skips.py`, `experiments/E91_cv.csv`, `experiments/E92_cv.csv`
- E89 MD Public 점수 기록: 같은 ZIP 내부 E89 MD 설명 문서 및 `experiments/E89.log`
- 기존 ExtraTrees OOF: `../extratrees_mae_experiment/oof_criterion_predictions.parquet`
