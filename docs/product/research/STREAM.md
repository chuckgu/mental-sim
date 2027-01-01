# 외부 모델 환경에서 직접 연결하기

참가자는 로컬 모델 프로세스에서 Studio를 자식 프로세스로 실행한다. 모델 환경에는 MuJoCo나 Studio 패키지가 필요 없다. Studio가 현재 관측 한 줄을 보내면 제어기가 다음 100 ms의 요청 하나를 돌려준다. [표준 라이브러리 예제](../../../examples/research/client.py)의 `decide(obs)`를 교체하거나 다른 언어에서 같은 JSON Lines 규격을 구현한다.

후궁을 열고 판단하는 과제는 내시경 화면과 팔의 힘을 주고받는 [별도 규격](LAMINOTOMY.md#내-정책-연결하기)을 쓴다.

## 평가와 개별 실험

```bash
./studio setup --track quick
python3 -I -S examples/research/client.py --track quick --agent lab-v1 \
  --out my-entry.json --receipt my-receipt.json
./studio score my-entry.json --out my-results.json
./studio leaders --track quick
```

`-I -S`는 예제 제어기가 설치된 Python 패키지 없이 실행되는지 확인하기 위한 옵션이다. 학습 모델이 설치된 환경에서는 해당 옵션을 빼고 사용한다. `--studio /path/to/mental-sim/studio`로 다른 체크아웃의 실행 파일도 지정할 수 있다.

```bash
python3 examples/research/client.py --case 005 --lag-ms 100 --rgb-every 5 \
  --out local-run.json --receipt local-receipt.json
./studio replay local-run.json --out replay.json
./studio instant local-run.json --event force --out peak
```

- `--track`은 공개한 평가 순서로 모든 회차를 실행하고 [리더보드 제출](WORKFLOWS.md) 파일을 만든다. `stress`와 `precision`은 전체 설치가 필요하다. `--agent`로 제어기와 버전을 식별한다. 참가자가 직접 만든 행동열만 제출된다.
- `--case`는 [Studio](http://127.0.0.1:8780/spine)에서 열어 분기할 수 있는 프로젝트를 만든다. `--rig`, `--lag-ms`, `--workspace`를 추가할 수 있다. [로컬 CT](WORKFLOWS.md#5-자체-ct와-분할을-로컬에서-사용하기)를 사용하면 그 관측과 결과를 해당 권한 범위에 보관한다.
- `--rgb-every N`은 단계 번호가 N의 배수일 때 현재 RGB를 추가한다. 시작은 단계 0이며 기본값 0은 이미지 전송을 끈다. 1은 모든 관측, 5는 0.5초 간격이다. 중간 관측에는 이전 이미지가 들어가지 않는다. 1부터 105까지 설정할 수 있다.
- `--receipt`는 예제 클라이언트가 수신한 건수와 해시를 별도 보관한다. 기존 파일은 덮어쓰지 않는다.

## 스트림 규격

`./studio stream --track quick --agent lab-v1 --out my-entry.json`의 표준출력은 UTF-8 JSON Lines다. 로그는 표준오류로 구분한다. 각 줄을 LF로 끝내고 출력 버퍼를 비운다. 순서대로 아래 메시지를 교환한다.

|Studio 메시지 `type`|제어기가 하는 일|
|---|---|
|`hello`|`format`이 `drillbench.policy-stream/1`인지 확인한다. `episodes`, `horizon`, `actions`, `hz`, `timeout_s`, `rgb_every`, `output`을 읽는다. 응답은 없다.|
|`observe`|`episode`, `id`, `obs`를 읽는다. 단계 0에서 회차별 메모리를 초기화한다. 같은 ID와 요청을 JSON 한 줄로 표준입력에 쓴다.|
|`terminal`|회차의 마지막 관측을 읽는다. `obs.step`은 105, `obs.done`은 true다. 응답은 없다.|
|`complete`|전체 결과 파일이 생성됐다. `episodes`, `requests`, `observations`, `images`, `sha256`, `observation_sha256`을 대조하고 프로세스의 정상 종료를 확인한다.|

가령 첫 관측에 다음처럼 응답한다.

```json
{"id":0,"request":"hold"}
```

회차와 요청 ID는 0부터 센다. ID는 회차가 바뀌어도 계속 증가한다. 한 회차에서 105번 응답한다. 표준입력 한 줄은 줄바꿈을 제외하고 최대 1,024바이트다. 잘못된 순서, 중복 키, 추가 필드, 허용 목록 외 명령, 완성되지 않은 줄, 조기 연결 해제는 오류다. `--timeout`은 각 관측 출력이 끝난 뒤 응답 한 줄을 받는 실제 시간으로 기본 60초, 최대 3,600초다. 시간 초과 시 누락된 명령을 채우지 않고 종료한다. 평가 결과 파일은 전체 회차의 요청을 받은 뒤 한 번에 생성한다.

관측 해시는 받은 순서대로 `observe`와 `terminal`의 원본 UTF-8 바이트와 각각의 LF를 이어 SHA-256으로 계산한다. 설정·완료 메시지와 응답은 제외한다. 결과 해시는 생성된 파일 자체에 대한 SHA-256이다. 이미지 렌더러나 라이브러리가 달라지면 관측 해시도 달라질 수 있다.

## 제어기 관측

|필드|의미|
|---|---|
|`step`, `time_s`, `done`|현재 회차의 적용 단계 수, 가상 시간, 종료 여부|
|`position_mm`, `commanded_mm`, `axis`|기구 끝과 목표 XYZ, 끝에서 축 방향으로 향하는 단위 벡터|
|`joint_deg`, `torque_nm`|여섯 관절의 각도와 토크 명령|
|`force_n`, `peak_n`|현재 합성 공구 반력 벡터와 지금까지의 최대 크기|
|`tool`, `spindle`, `status`, `applied`, `queued`, `lag_ms`|현재 도구, 회전 상태, 실행 상태, 적용 명령, 대기 명령과 지연|
|`planned_plane`, `bound_mm`, `load_limit_n`|설정된 위치 편향이 반영된 기준면 Z 좌표(mm), 선언된 오차 한계와 하중 경보 설정|
|`feed_mm_s`, `tool_radius_mm`, `tool_aspect`|전진 속도, 현재 도구 반경과 축 비율|
|`rgb_png`|선택적 Base64 PNG, 720 × 720, RGB 8비트, 원본 관측 시각|

좌표는 오른쪽·위쪽·뒤쪽을 양의 X·Y·Z로 하는 작업대 좌표다. 전송하는 항목에 원 CT, 실제 기준면, 분할, 골 제거 정답, 평가 점수는 포함되지 않는다. 공개 순서와 관측값에서 조건을 추론할 수 있으며 동일 계정의 파일 접근은 운영체제가 관리한다. 별도 프로세스만으로 비공개 평가나 부정행위 방지를 보장할 수 없다.

## 교환 검증

공개 예제 정책은 기계 신호를 사용한다. RGB를 읽어 전달하는 검사는 영상 기반 제어 성능 시험과 구분한다.

- 빠른 평가에서 RGB 전송 주기를 1로 설정했다. 4회차에서 424장과 명령 420개를 교환했다. 동일한 참가자 이름으로 `./studio challenge`가 만든 행동 제출 파일과 바이트 단위로 일치했다. 성공은 4/4였다.
- 정밀 평가에서는 전송 주기를 25로 설정했다. 24회차에서 관측 2,544개 중 120장과 명령 2,520개를 교환했다. 동일한 제어기의 제출 파일이 일치했다. 성공은 2/24, 위반은 16/24였다. [알려진 조건의 순위](../../../benchmarks/README.md)를 참고한다.
- [자동 시험](../../../tests/test_research_stream.py)은 샘플 PNG를 프로젝트 재생과 대조하고 입력 오류와 조기 종료, 명령 누락을 검사한다. 시뮬레이션 시간 100 ms는 실제 장비의 실행 주기나 최대 통신 지연을 입증하지 않는다.
