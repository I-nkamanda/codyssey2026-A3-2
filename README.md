# A3-2 움직이는 물체 따라가기

OpenCV 배경 차분, 중심점 거리 기반 ID 유지, ORB 특징점으로 비디오를 처리한다. 학습된 객체 탐지 모델이나 사람 분류는 사용하지 않는다. 영상 위에 상자, 경로, ID, 처리 속도를 표시하고, 등록 사진과 충분한 ORB 매칭이 확인되면 `TARGET DETECTED`를 띄운다.

## 실행

```bash
python -m pip install -r requirements.txt
python evaluate.py
python video_tracker.py --video outputs/overlap.mp4 --target outputs/target.png
python video_tracker.py --camera 0 --target outputs/target.png
python video_tracker.py --headless --video outputs/overlap.mp4 --target outputs/target.png --output outputs/tracked_overlap.mp4
```

창을 사용하는 모드에서 `p`는 일시정지, `s`는 현재 화면을 PNG로 저장, `q` 또는 Esc는 종료다. 창이나 카메라가 없는 환경에서는 파일 입력과 `--headless`를 사용한다. 검증은 파일 모드에서 완료했다. 카메라 장치와 GUI 키 입력은 별도로 실기 검증하지 않았다.

## 검증

네 조건에 대해 길이 25.2초의 통제 영상을 만들었다. 첫 30프레임은 배경을 익히는 구간이다. 이후 움직임을 10·10·5·5개 이벤트로 구성하고 정답 물체별 위치와 가려짐을 계산했다. 통제 영상의 자동 계수와 대표 프레임의 시각 확인을 분리했다.

| 조건 | 이벤트 | ID 바뀜 | 10프레임 이상 추적 실패 | 실패 이벤트 비율 |
|---|---:|---:|---:|---:|
| 단일 이동 | 10 | 0 | 0 | 0% |
| 두 물체 겹침 | 10 | 20 | 0 | 0% |
| 정지 후 재이동 | 5 | 5 | 5 | 100% |
| 조명 급변 | 5 | 4 | 0 | 0% |

기본 배경 학습률은 0.02다. 실패 비율은 장시간 미검출만 집계하므로, 0%인 겹침 조건에서도 ID는 바뀔 수 있다. 짧은 미검출도 [평가 CSV](reports/tracking_trials.csv)에 별도로 기록했다.

실제 영상은 [OpenCV 예제 vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi)의 앞 250프레임(10 FPS, 25초)을 별도로 처리했다. 영상 파일은 저장소에 포함하지 않았다. 아래 명령으로 재현할 수 있다.

```bash
mkdir -p data
curl -fL 'https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi' -o data/vtest.avi
python video_tracker.py --headless --video data/vtest.avi --output outputs/tracked_pedestrians.mp4 --max-frames 250
```

[상세 평가](reports/evaluation.md) · [측정값](reports/metrics.json) · [학습 문서](study/learning-guide.md) · [동료평가 PDF](study/peer-review-slides.pdf)
