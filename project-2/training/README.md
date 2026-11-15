# training — 챌린지 2 GMM 학습

train 데이터(라벨 없이)로 가우시안 혼합 모델(GMM)을 학습해 `model.pkl`을 만든다.
제출 1·2·3은 모두 이 `model.pkl`을 쓰고, 차이는 `submission.py`의 test-time adaptation 방식뿐이다.

## 파일
| 파일 | 역할 |
|---|---|
| `train_step5.py` | 실행 파일. train X로 GMM을 학습해 `model.pkl` 저장 |
| `gmm_lib.py` | GMM + EM 구현 (`fit_gmm_model`) |
| `kmeans_lib.py` | EM 초기화용 k-means++ (`kmeans_pp_init`, `sq_dist`) |

의존 관계: `train_step5.py` → `gmm_lib.py` → `kmeans_lib.py` (세 파일을 같은 폴더에 둔다). NumPy만 사용.





