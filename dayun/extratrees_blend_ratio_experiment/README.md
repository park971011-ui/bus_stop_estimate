# E89 MD · ExtraTrees 혼합 비율 비교

저장된 동일 120,769개 월·화·수 OOF 행에서 E89 MD와 leaf=5 ExtraTrees 예측의 90:10, 80:20, 70:30 가중평균을 비교했습니다. 전체 MAE는 70:30에서 세 후보 중 가장 낮았고, 80:20보다 0.009784초 낮았습니다.

| E89 MD:ExtraTrees | Pooled MAE | Pooled RMSE |
|---|---:|---:|
| 90:10 | 23.158942 | 40.585661 |
| 80:20 | 23.131770 | 40.451528 |
| 70:30 | **23.121986** | **40.372750** |

비교는 반복 사용된 내부 검증 자료이며 Public 점수 개선은 확인되지 않았습니다. 세 비율 가운데 관측된 결과를 요약한 것이며, 최적 비율을 입증한 결과는 아닙니다.

## 파일

- 상세 조건·날짜별 결과: [비율_비교_결과.md](비율_비교_결과.md)
- 전체·날짜별·노선별 MAE/RMSE: [overall_metrics.csv](overall_metrics.csv), [daily_metrics.csv](daily_metrics.csv), [route_metrics.csv](route_metrics.csv)
- 행별 계산값: [oof_ratio_predictions.parquet](oof_ratio_predictions.parquet)
- 재현용 계산 코드: [calculate_blend_ratio.py](calculate_blend_ratio.py)
- 독립 검산 코드와 결과: [verify_blend_ratio_output.py](verify_blend_ratio_output.py), [independent_verification.json](independent_verification.json)
- 제출 후보: [final_E89_ET48_leaf5_seed0_wd30.csv](../final_submission/final_E89_ET48_leaf5_seed0_wd30.csv)

실행에는 저장된 leaf 실험 OOF, E89 MD 제출 CSV, ET 목·금 예측, `data/final/test.parquet`, `data/final/sample_submission.csv`가 필요합니다. 지정된 Python 환경에서 `calculate_blend_ratio.py`를 실행한 다음 `verify_blend_ratio_output.py`로 확인합니다. 스크립트는 후보 파일이 이미 있으면 덮어쓰지 않습니다.
