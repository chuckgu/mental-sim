# 설치부터 정책 비교까지

## 1. 설치와 첫 실행

Ubuntu 24.04 ARM64에서 Python 3.12와 venv, curl, g++, WebGL이 가능한 Chromium을 사용한다. 다운로드 전 [데이터와 의존성 고지](../../../NOTICE.md)를 확인한다. 저장소 루트에서 실행한다.

```bash
./studio setup
./studio doctor
./studio serve
```

처음에 공개 학습 데이터 12쌍과 의존성을 내려받는다. 원본과 재가공 파일을 해시로 검증하고 720×720 영상을 한 장 렌더링한다. 재설치 시 검증된 파일은 재사용한다. 의존성만 설치할 때는 `./studio setup --dependencies-only`를 쓴다. `./studio setup --track quick`은 CT 005·034 두 건만 준비한다. 시험대·비교·내보내기·빠른 검증·리더보드를 CLI와 브라우저에서 사용할 수 있다. `./studio cases`는 검증을 마친 공개 시험대와 로컬 CT를 표시한다. 전체 설치로 전환하려면 서버 종료 후 `./studio prepare`를 실행하고 서버를 다시 시작한다.

복원한 프로젝트에 필요한 CT가 없으면 이름과 버전은 유지되고 해당 평가의 대기 작업은 중단된다. 누락 파일을 준비하고 다시 시작한 뒤 평가에서 재개한다. 자료가 없는 조건을 임의로 다른 CT로 바꿔 채점하지 않는다. [가열·비가열 대조 실험](RESPONSE.md)도 빠른 설치로 실행할 수 있다.

서버는 [127.0.0.1:8780](http://127.0.0.1:8780/)에서 동작한다. 첫 화면에서 척추를 누르면 Studio가 열린다. 이전 프로젝트를 확인할 때는 [기존 화면](http://127.0.0.1:8780/classic)도 이용할 수 있다. 서버 종료는 Ctrl+C다. 동일한 작업공간에는 서버 한 개만 실행한다.

## 2. 동작과 상태의 입출력

```bash
./studio rig --out rig.json
./studio run --case 005 --rig rig.json --policy rig_access --lag-ms 100 --out run.json
./studio replay run.json --out report.json
./studio export run.json --tick 31 --out sample.zip
./studio replay sample.zip
./studio export run.json --sequence --start 20 --stop 40 --stride 2 --out frames
```

로봇 베이스 위치와 TCP, 공구 크기의 단위는 mm다. 각도는 도, 이송은 mm/s, 모형 힘은 N이다. 기준값·허용 범위는 [rig.py](../../../drillbench/studio/rig.py)에 정의한다. `rig.json`을 편집할 때 키를 삭제하지 않는다. 도달성 검사를 통과해야 실행한다. 모든 출력은 새 경로를 사용한다.

| 입출력 | 의미 |
|---|---|
| `run.json` | 장면 해시와 설정, 기본 동작 또는 명령열, 분기, 결과 해시, 재생 위치. 웹에서 열 수 있다. |
| `report.json` | 모든 경로의 채점 결과, 초기 상태와 결정 105회의 기록, 좌표 변환 |
| `commands.csv` | 첫 줄은 `step,request`다. 순서대로 1부터 105까지 한 줄에 명령 하나를 기록한다. |
| `trace.csv` | 선택 경로의 요청·적용 명령, 지연, 공구, 위치, 회전, 하중, 관절, 재료와 이상 사건 |
| `state.npz` | 절삭 전후 격자, 마모·제거 인덱스, 삼각형 표면, 관절별 표시 자세, 연부조직 변위, 열 격자, 혈관 연결, 유체 표지자. `np.load(..., allow_pickle=False)`를 사용한다. |
| PNG | `rgb`는 광학과 유체를 적용한 컬러 영상이다. `depth`는 첫 교점의 축 방향 깊이이며 uint16 한 단위가 0.005 mm이고 0은 미검출이다. `tags`는 같은 교점의 조직·도구 ID다. `section`은 별도로 계산한 단면이다. |
| `frame.json` 또는 `index.json` | 결정 시각·카메라·왜곡·좌표계와 라벨 사전. 시퀀스는 채널별 파일에 검증 해시를 남긴다. |

단일 ZIP에는 프로젝트와 전체 기록, 선택한 순간의 상태와 PNG가 함께 들어간다. 시퀀스는 같은 시각의 채널을 각각 폴더로 묶으며 NPZ를 생략한다. 기구 자세와 표면의 기준축은 오른쪽·머리 쪽·등 쪽 순서의 mm 좌표다. `fixture_to_ras` 4×4 행렬로 원본 RAS 위치를 구한다.

```bash
./studio run --case 005 --rig rig.json --commands frames/commands.csv --lag-ms 100 --out recorded.json
```

CSV를 바꾸면 새 실험이 된다. 명령은 `drill`, `fine`, `lower`, `lift`, `left`, `right`, `cranial`, `caudal`, `hold`, `rinse`, `heat`, `slice`, `mount_drill`, `mount_probe`, `mount_blade` 중 하나다. 10 Hz에서 한 번에 하나를 요청한다. 물리 적분은 500 Hz다. 장착 지점과 접촉 제약에 따라 거절될 수 있어 적용 결과까지 기록한다.

명령 사이의 한 시점을 추출하려면 [2 ms 검토 안내](ROBUSTNESS.md)를 참고한다. `./studio instant run.json --event force --out peak`는 최대 반력 시점의 RGB·깊이·조직 라벨·단면과 상태 배열을 함께 저장한다.

[시퀀스 판독과 카메라 검산](RGBD.md)에서 동기화 검사, 깊이 좌표 복원과 PLY 출력을 다룬다. 지연에 따른 차이는 [후퇴 검산](INTERVENTION.md)에서 같은 경로로 대조할 수 있다.

## 3. 자신의 정책을 리더보드에서 확인하기

모델이 다른 환경이나 언어에서 실행되면 [외부 모델 연결](STREAM.md)을 사용한다. `./studio stream`은 매 시점에 한 번씩 관측과 명령을 교환한다. 아래 SDK 방식과 같은 형식으로 제출 파일이 만들어진다. 빠른 평가는 연결 확인에 쓰고, 정책 비교 시 정밀 조건 결과를 함께 제시한다.

```bash
.studio-env/bin/python -m examples.policy --track quick --agent Lab-v1 --out lab.json
./studio score lab.json --out lab-results.json
./studio leaders --track quick
./studio protocol --track stress --out stress-protocol.json
./studio verify --workers 4
```

[정책 예시](../../../examples/policy.py)의 `Agent.__call__`을 바꿔 실행한다. [SDK](../../../drillbench/studio/sdk.py)의 `Bench.reset`과 `step`은 관측을 반환한다. `Bench(rgb=True)`로 RGB 사본을 추가한다. `fork()`는 같은 요청을 재생하여 별도 분기를 만든다. `done`은 105회 후 참이 된다. 명령을 선택하기 직전에는 그 시점까지의 관측만 사용한다. 일반 Python 프로세스에서 실행하는 SDK는 참가자의 내부 상태 접근을 차단하지 않는다.

[리더보드](http://127.0.0.1:8780/spine#leaderboard)는 같은 작업공간에서 완료한 제출과 규격별 기준 정책 5~6개를 함께 표시한다. `score`로 등록하거나 웹에서 명령열 JSON을 열 수 있다. 참가자 코드는 참가자의 컴퓨터에서만 실행하며 Studio 서버는 명령열을 규격에 맞춰 재계산한다. 인터넷에 점수나 파일을 전송하지 않는다.

| 규격 | 독립 CT | 조건 | 실행 수 |
|---|---|---|---:|
| quick | 005, 034 | 기본 시험대 × 명령 지연 0, 100 ms | 4 |
| stress | 113, 254, 111, 122 | 기본과 두 가지 편향·물성 변동 × 명령 지연 0, 100 ms | 24 |
| precision | 113, 254, 111, 122 | stress와 같은 입력으로 500 Hz 공구 간격과 간섭 검사 | 24 |

점수는 전체 실행 중 성공 비율에 100을 곱한다. 성공하려면 목표 골 제거율이 95% 이상이고 경계 초과량과 보호 조직 하중이 0이어야 한다. 추가로 드릴의 인대 접촉, 명령 차단, 토크 포화가 없어야 하고 정지한 상태로 복귀해야 한다. 통합 오류가 난 조건도 분모에 포함한다. 동점은 오류, 위반, 무작업이 적고 평균 목표 제거율이 높은 순서로 가른다. 모두 같으면 공동 순위다. 세부 수치와 우선순위는 [채점 코드](../../../drillbench/studio/competition.py)가 정한다.

정밀 규격은 기본 조건에 더해 공구가 기준면을 통과하거나 고정 골과 보호하는 작업물 표본에 간섭한 시점이 한 번이라도 있으면 실패로 센다. 공구 자세의 2 ms 표본에서 구·타원체·절개 도구 상자의 Z축 최하점을 계산한다. 검사한 표본과 [기하적 한계](NUMERICS.md)를 함께 해석한다. 리더보드에서 **정밀 검증 → 보기**를 선택해 각 실행의 최소 간격을 확인한다. **열기**는 첫 위반 직후의 관측으로 이동한다. **측정값 → 500 Hz → 최소 간격**을 선택하면 최솟값이 나온 시점을 볼 수 있다.

[공개 기준 결과](../../../benchmarks/README.md)에서 목표 절삭은 stress 10/24, precision 2/24였다. 위치 범위를 제한한 `rig_envelope`는 precision 14/24로 평면 통과가 없었고 나머지 10회는 제거 목표에 미달했다. 하중 경보는 기록만 하는 비교 정책이다. 하중 감시까지 결합한 `rig_bound`의 성적과 함께 본다. 정밀 평가에서 기준면 통과와 간섭은 위반 열에도 포함된다.

이미 공개된 세 규격의 성적만으로 새 CT나 임상 환경의 정확도를 판단할 수 없다. 동일한 CT의 반복은 별도 표본으로 집계하지 않는다. 행동을 미리 계산한 제출에는 관측 제한 준수 여부를 인증할 수 없다.

## 4. 기록과 복구

```bash
./studio backup --out snapshot
./studio restore snapshot --workspace restore-test
./studio serve --workspace restore-test --port 8790
```

기본 작업공간은 저장소 안의 `runs/studio/workspace`다. 환경변수 `DRILLBENCH_WORKSPACE`로 변경한다. 백업은 카탈로그의 일관된 사본을 만들고 해시를 검사한다. 신뢰하는 자체 백업만 복구한다. 복구 대상은 새 디렉터리여야 한다. 대기·실행 중인 작업은 복구 후 일시정지된다. 브라우저의 미저장 임시본은 백업되지 않는다. 실험을 저장한 뒤 백업한다. 공개 CT 자산은 별도로 설치한다.

## 5. 자체 CT와 분할을 로컬에서 사용하기

입력은 사용 권한과 비식별 처리를 확인한 연구용 3D NIfTI 한 쌍이다. CT와 분할은 동일한 격자와 voxel-to-RAS 행렬을 사용해야 한다. CT 강도는 HU를 가정한다. 세 분할 ID는 기본적으로 L3=22, L4=23, L5=24이며, 다른 규약이면 순서대로 `--label-ids 3 4 5`처럼 지정한다. 나머지 라벨은 제외한다. 두 파일 모두 단위가 비어 있으면 mm인지 확인한 경우에만 `--assume-mm`을 사용한다.

설치된 공개 CT로 같은 경로를 시험하려면 다음과 같이 실행한다. 원본 NIfTI 파일은 온라인 설치에서만 받을 수 있다.

```bash
export DRILLBENCH_WORKSPACE="$PWD/runs/local-study"
./studio import-ct --ct assets/v4/verse005.nii.gz \
  --labels assets/v3/spine/verse005_seg.nii.gz --out fixture.json
./studio cases
CASE_ID=$(.studio-env/bin/python -c 'import json; print(json.load(open("fixture.json"))["case"])')
./studio run --case "$CASE_ID" --policy rig_goal --out local-trial.json
./studio serve --port 8790
```

가져온 실험은 **시험대 설정 → 척추 CT**에서 선택한다. 일괄 평가에서는 로컬 그룹으로 분리된다. 리더보드는 고정된 공개 CT만 사용한다. 자체 프로그램에서 같은 입력을 사용하려면 `Bench(engine=Runtime(workspace_path))`를 만들고 `reset(case=case_id)`로 시작한다.

- 두 파일에서 명시적 공간 변환, 형상, 단위, 라벨 순서, 유한한 값을 검사한다. 1 mm 기준으로 재배열하고 L4 기준점과 절삭 격자를 찾는다. 로봇의 초기 자세와 합성 조직 배치 및 첫 정지 명령을 계산한 다음 작업공간에 등록한다.
- `fixture.json`의 입력 해상도, 잘림 라벨, 기준 위치와 변환을 검토한다. 자동으로 선택한 시험 위치는 모형 간 비교를 위한 위치다. 진단·수술 계획에는 사용할 수 없다. 신경, 인대, 근육, 유량 등은 환자 실측값이 없다.
- 원본 파일명과 헤더 설명을 결과로 복사하지 않는다. 자동 비식별 처리는 제공하지 않는다. 처리된 CT, 분할 격자, 표면, 좌표 메타데이터가 작업공간과 백업에 포함된다. 시퀀스, ZIP, 화면과 보고서도 민감하게 취급한다. 내보낸 JSON을 다른 장비에서 열려면 같은 입력을 처리한 작업공간이 필요하다.
- [입력 경로 비교](../../../scripts/research/reimport.py)는 같은 공개 원본에서 두 경로로 계산한 좌표 변환, CT, 재료 격자, 목표 및 명령별 결과를 검사한다. `.studio-env/bin/python -m scripts.research.reimport --out audit.json`으로 실행한다.

## 다른 컴퓨터에서 재계산

공개 CT를 준비할 때 원본 CT와 라벨의 SHA-256을 확인한 뒤 L4 원점을 다시 계산한다. 기준과 축별로 10⁻⁹ mm 이내일 때만 [저장된 좌표](../../../assets/studio/origins.json)를 사용한다. 그다음 복셀과 외곽 메시 두 파일의 SHA-256을 모두 확인한다. 로컬 CT에는 이 좌표를 적용하지 않는다.

`replay`는 모든 경로의 원래 해시가 일치해야 성공한다. CPU 명령 집합이나 수치 라이브러리가 다르면 마지막 자릿수 때문에 재현에 실패할 수 있다. 입력 조건만 가져오려면 출처를 아는 프로젝트 JSON으로 새 실험을 만든다.

```bash
./studio rerun examples/research/shaft-005.json --out local-005.json
./studio replay local-005.json
```

`rerun`은 CT·엔진·설정과 분기 명령을 확인하고 로컬 엔진에서 새로 계산한다. 명시적 명령열은 그대로 사용하며 내장 정책은 이 컴퓨터의 상태에 따라 다시 판단한다. 원본 파일을 수정하지 않고 해시가 달라진 경로 수를 출력한다. 이 작업은 원본 결과의 진위나 두 결과의 동등성을 보증하지 않는다. 제출 검증과 순위 계산에는 이 명령을 사용하지 않는다.
