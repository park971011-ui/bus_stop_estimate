# ET48 max_features 비교

ET48 leaf=5 모델에서 `max_features=0.6` 기준과 `0.4` 후보를 비교합니다. 혼합식은 E89 MD 70% + ExtraTrees 30%입니다.

## 월요일 결과

월요일 후보 혼합 MAE는 23.383202초, 기준은 23.380095초로 후보가 0.003107초 높았습니다. 모델 적합 시간이 2,172.062초로 20분 제한을 넘었으며, 화·수요일 학습은 진행하지 않았습니다.

점수는 반복 사용된 내부 검증 결과이며 Public 개선 여부는 미확인입니다. 조건과 한계는 [실험 보고서](실험_보고서.md)를 참조하세요.

- 지표: [metrics.csv](metrics.csv)
- 행별 예측: [predictions_2024-09-23.parquet](predictions_2024-09-23.parquet)
- 설정·체크포인트 검증 정보: [run_config.json](run_config.json)
- 독립 검산: [validation_result.json](validation_result.json)
- 월요일 ET 후보 체크포인트: [NPZ](checkpoints/et48_abs_leaf5_maxfeat04_n100_2024-09-23.npz)
