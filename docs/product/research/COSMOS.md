# Cosmos-H · 관측 모델을 평가하는 순서

현재 버전은 자체 렌더러로 RGB, 축 방향 깊이, 조직 ID와 단면을 출력한다. 프로젝트 안에 NVIDIA 가중치나 추론 서비스는 포함되지 않는다.

## 첫 비교

[Cosmos-H-Surgical Transfer의 고정 버전 문서](https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical/blob/60b9b314be68038746975123f8e1464596ab9203/docs/inference.md#L121-L149)를 기준으로 동일한 궤적에서 깊이와 분할 조건을 각각 시험할 계획이다. 아래 명령은 비교에 사용할 원본 관측과 메타데이터를 저장한다.

```bash
./studio run --case 005 --policy rig_access --out scope.json
./studio export scope.json --sequence --start 0 --stop 105 --out original
```

1. 시각·카메라·실험·경로 해시를 맞춘다. 원본 렌더와 영상 보정을 대조군으로 둔다. 생성 결과는 다른 폴더에 저장한다.
2. 공구 끝 투영 오차, 공구 누락, 가시 영역 절삭 경계, 가림 해제 뒤 제거한 뼈가 다시 보이는 비율을 측정한다. 가려진 영역의 상태는 시뮬레이터가 유지한다.
3. 같은 명령을 재생한 경우 접촉, 하중, 골 제거량과 점수의 동일성을 검증한다. 관측이 달라져 정책이 다른 행동을 선택하면 새 명령열로 평가한다.
4. 실제 영상과 비교할 때 연속 녹화 묶음을 개발군과 평가군으로 분리한다. 사람이 조작한 영상만으로 로봇의 힘·자세·손상량을 실측했다고 간주하지 않는다. 공개 배포용 자료와 내부 영상은 분리한다.

## 이후 판단

[Cosmos-H-Surgical-Simulator](https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator/tree/33ddd5ef376de3cfe68ea0a27b9ada45958d6bc2)는 동작 조건으로 이후 영상을 추론하는 별도 실험 대상이다. 검토할 항목은 기구와 제어의 의미를 보존하는 입력 변환, 시간 누출 검사, 척추 과제의 독립 정확도와 추론 지연이다. 물리 검증과 벤치마크 채점은 수치 시뮬레이션에 남긴다.
