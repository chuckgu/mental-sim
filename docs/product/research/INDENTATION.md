# 연조직 압입과 힘 단위의 검산

[제품 계획](PLAN.md) · [해석식과 반력](../../../scripts/research/indentation.py) · [Newton 실행기](../../../scripts/research/newton_vbd.py) · [조건표](../../../scripts/research/elastic_study.py)

## 비교 대상

0.17-C에서 합성 시편으로 힘과 변위를 보정하기 위한 별도 계산이다. 기존
스프링의 운동, 이전 세 트랙과 점수는 유지한다. 사람 조직의 강도나 안전한
힘을 추정할 수 없다. 수술 영상에서 탄성률이나 힘을 읽지 않았다.

- 지름 4 mm 강체 구가 두께 10 mm 블록의 중심을 100 ms 동안 0.5 mm 누르고
  200 ms 동안 위치를 유지한다. 아래 면은 고정하고 옆은 자유롭게 둔다.
  주 조건에서 정사각형 밑면의 변은 10 mm, 격자 간격은 0.5 mm다.
  정육면체 하나를 사면체 5개로 나누고 사면체 질량을 네 꼭짓점에 균등 배분한다.
  윗면 중심에 항상 노드가 있고 표면 접촉 반경은 0이다.
- 탄성률 100 kPa, 푸아송비 0.45, 등방성, 마찰·중력 0, 마디 접촉 강성
  1,000 N/m와 Newton의 `k_damp=0.001`은 가정이다. 밀도 1,142 kg/m³는
  [IT’IS V4.1 인대 값](BIOHEAT.md)을 빌렸다. 2 ms마다 24회 반복한다.
  `soft_contact_gap` 0.2 mm는 접촉 후보를 찾는 폭이다.
- [Newton VBD 1.9.0](https://newton-physics.github.io/newton/1.9.0/solvers/vbd.html)의
  변형체와 운동을 지정한 구를 쓴다. 충돌과 솔버에서 모두
  [RUN_TO_RUN](https://newton-physics.github.io/newton/1.9.0/concepts/determinism.html)을
  선택하고 빠른 수학 최적화를 끈다. CPU는 점별 계산, GPU는 타일 계산을
  쓴다. 장치별로 별도 프로세스에서 다시 실행해 전 시점 위치·속도·접촉력
  배열의 SHA-256과 시간 이외의 출력을 비교한다. 장치 간 비트 일치는 요구하지 않는다.

## 힘을 비교하는 세 방법

1. 구에 작용하는 접촉력의 z 성분을 합한다. 명령 변위와 함께 맨 위 중앙
   노드의 실제 하강 거리도 기록한다. 접촉 강성이 유한해서 둘이 다를 수 있다.
2. 마지막 반복에서 나온 점 좌표로 구와의 겹침을 다시 구해 법선 스프링
   반력을 더한다. 솔버가 한 스텝 동안 접촉면을 근사하는 오차를 본다.
3. 고정된 노드를 가상 변위시켰을 때의 탄성 에너지 변화율로 지지 반력을 구한다.
   기준 사면체의 변형 기울기 F, 부피비 J, 라메 상수 μ, λ에 대해 1차
   Piola 응력 `μF + ((λ+μ)(J−1)−μ) cof(F)`를 배정밀도로 독립 계산한다.
   [단일 사면체의 에너지 차분 시험](../../../tests/test_research_indentation.py)으로
   부호와 단위를 점검한다. 관성과 감쇠는 이 정적 계산에 들어가지 않는다.

마지막 100 ms의 평균과 모집단 표준편차를 적는다. 이 구간의 앞·뒤 절반 평균차
2%, 평균 지지 반력 오차 5%, 위치로 다시 구한 반력의 최대 오차 2%, 표준편차
10% 이내를 정지 진단으로 정했다. 모두 평균 구 반력에 상대적인 값이다.
초기 하중도 10 µN 이하여야 한다. 이 기준은 계산 상태를 분류하는 가정이다.
시간은 첫 준비 스텝 이후 충돌·시간 적분·배열 읽기를 포함하고 별도 응력 계산과
스크립트 기록은 뺀다. GPU 동시 작업에 따라 달라진다.

## 해석식

반공간에 대한 Hertz 힘 `4E√R δ^(3/2) / (3(1−ν²))`은 **0.083595 N**이다.
밑면이 붙은 유한 두께 보정은 [Dimitriadis 등](https://pubmed.ncbi.nlm.nih.gov/11964265/)의
[압축 가능한 층의 일반식 2.8–2.9](https://escholarship.org/content/qt5rh5b8tq/qt5rh5b8tq.pdf?t=qmk7r9#page=41)를
사용해 **0.093244 N**이다. `√(Rδ)/h=0.10`이고 4차 항의 부호까지 일반식에서
계산했다. 작은 변형과 가로 방향으로 넓은 층을 가정한 비교다. 구 반경 대비
깊이는 0.25이고 유한 폭 블록의 비선형 계산과 차이가 생길 수 있다. 명령 깊이와
실제 중앙 변위 각각으로 계산한 이론 하중을 모두 남긴다.

## 재현

[전용 환경](https://newton-physics.github.io/newton/1.9.0/guide/installation.html)에서만
Newton을 설치한다. Studio의 Warp 버전은 유지한다. 저장소 루트에서 실행한다.

```sh
python3.12 -m venv .build/reference-env
py=.build/reference-env/bin/python
"$py" -m pip install newton==1.9.0 warp-lang==1.19.0 numpy==2.2.6 scipy==1.18.1
for run in standard repeat coarse third wide wider wide_third half_dt short long flexible stiff undamped gpu gpu_repeat
do
    "$py" -m scripts.research.elastic_study .build/reference --case "$run"
done
"$py" -m scripts.research.elastic_study .build/reference --out .build/indentation.json
```

`gpu` 두 실행에는 CUDA 장치가 필요하다. 나머지는 CPU만으로 실행할 수 있다.
각 실행의 로컬 NPZ에는 시각(ms), 지령 깊이(mm), 반력 세 가지(N), 변위(mm),
횡력(N), 최대 겹침(mm) 순서의 이력과 마지막 점 좌표가 들어간다.

## 기존 스프링과 같은 모양을 옮기는 방법

[분리 코드](../../../drillbench/studio/tissue_fixture.py)는 `Patch`의 절차적
시편에서 한 구조만 꺼낸다. 그 구조 안의 스프링, 예압, 고정점과 접촉 반경을
보존한다. 별도 과정에서 [체적 메시](../../../scripts/research/tissue_mesh.py)를
만든다. 양쪽이 같은 지름 4 mm 구로 같은 표면 점에 처음 닿는 높이를 찾고 그
위치에서부터 이동량을 센다. 실제 조직을 스캔한 결과는 들어 있지 않다.

- 인대는 기존 두 겹의 점 사이를 채우고, 신경근과 오른쪽 근육은 각 고리와
  중심축을 잇는다. 경막은 안쪽으로 0.32 mm 두께를 붙여 속이 빈 상태를
  유지한다. 두께는 가정이다. 시편의 다른 조직이나 내부 유체의 지지는 없다.
- 인대·경막·신경근 밀도는 [열 물성](BIOHEAT.md)의 값과 같다. 근육 모사체에는
  대조 블록 밀도 1,142 kg/m³를 가정한다. 구조 차이를 보기 위해 네 모형
  모두 탄성률 100 kPa를 우선 적용한다. 인체 조직마다 실제로 같은 물성이라는
  의미가 없다. 스프링의 방향성과 예압을 등방성 참조 해석기에 이식하지 않았다.
- Studio 환경에서 `python -m scripts.research.tissue_mesh .build/mesh`로
  좌표, 연결, 고정점, 밀도와 반경을 저장한다. 이동할 때 배열 지문을 확인하고
  격자 경계에 불연속이 없는지 [면 공유 시험](../../../tests/test_research_tissue_fixture.py)으로
  점검한다. 이 전달 파일은 작업용으로만 쓴다.
