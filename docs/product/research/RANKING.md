# 여러 팀의 명령 파일로 리더보드 만들기

Studio의 **리더보드**에는 이 워크스테이션에서 평가한 기록이 남는다. 여러 연구자가 제출한 결과만 모아 공유할 때는 `rank`를 사용한다. 참가자 신원 등록, 원격 코드 실행, 자동 업로드는 없다.

[호스트별 재현 검사](PORTABILITY.md)에서 CPU에 따라 원시 해시가 달랐다. 참가자가 전달하는 동작 JSON에는 실행 결과가 들어가지 않는다. 운영자는 모든 참가자의 동작을 같은 기준 환경에서 계산한다.

## 참가자

[공개 평가 규격](../../../benchmarks/README.md)에서 한 트랙을 선택하고 정책 이름에 버전을 표시한다. 제출 파일은 공개 가능한 이름과 명령열만 담는다. Python 구현은 소유자가 관리하는 환경에서 실행한다.

```bash
./studio setup --track quick
./studio challenge --track quick --agent Example-v1 --out sample.json
./studio score sample.json --out local-check.json
```

정책을 바꾸려면 [Python 예제](../../../examples/policy.py)를 복사하거나 `drillbench.studio.sdk.make_entry`를 사용한다. 제출 대상은 `sample.json`이다. 로컬 점수표와 실험 저장소는 필요하지 않다.

## 운영자

```bash
./studio rank --track quick --out event sample.json
./studio verify-ranking event
```

여러 파일은 공백으로 구분해 명시한다. 서로 다른 트랙의 제출, 중복된 이름, 기준 정책과 같은 이름, 임의로 붙인 점수 필드가 있으면 실행 전에 거부한다. 같은 점수는 규격의 동점 규칙에 따라 공동 순위를 받을 수 있다. 이름이 달라도 동일한 명령을 쓸 수 있어 결과별 검증값을 함께 표시한다. 공개 평가가 허용된 파일만 지정한다.

- `rank`는 지정된 명령과 모든 기준 정책을 다시 계산한다. 공식 기준 결과와 다르면 새 리더보드를 만들지 않는다. 개별 참가자의 실행 오류는 해당 시도 실패로 집계한다. 일시 중단·완료 전 기록을 섞거나 사용자 작업공간에서 임의로 기록을 수집하지 않는다.
- `event/index.html`은 파일 하나로 복사해 오프라인에서 열 수 있다. 정책과 CT, 실패 유형별로 조회하고 CSV와 JSON을 내려받을 수 있다. 열에는 목표점과 실제 공구 위치 사이의 최대 추종 오차가 포함된다. 순위 CSV는 전체 정책, 하단의 선택 기록 CSV는 현재 필터에 해당하는 실행만 저장한다.
- 전체 재현에는 폴더를 통째로 보관한다. `submissions/`에는 정규화된 참가자 이름과 동작 원본이 포함된다. `standings.json`에는 실행별 점수와 순위, `protocol.json`에는 조건, `manifest.json`에는 결과 식별자와 파일 해시가 기록된다. CSV의 텍스트가 수식으로 해석될 수 있으면 앞에 작은따옴표를 붙인다. 원래 문자열은 JSON에 보존한다.
- `verify-ranking`은 내장된 참가자 명령을 신뢰한 로컬 Studio 엔진에서 다시 계산하고 동일한 버전의 출력과 대조한다. 외부에서 받은 HTML을 열기 전 검증할 수 있다. 파일 변경이나 다른 빌드를 감지할 수 있지만 누가 제출했는지, 정책이 사용할 수 있는 관측만 사용했는지는 보증할 수 없다. 동일 버전에서 재현할 수 있도록 Git 커밋도 기록한다.

## 정밀 평가 예제

```bash
./studio prepare --track precision
./studio rank --track precision --out precision --workers 8
./studio verify-ranking precision --workers 8
```

입력 파일을 생략하면 기준 정책만 재실행한다. 정밀 트랙에서는 6개 정책이 각각 24개 조건을 수행한다. 각 조건은 4개 CT 중 하나와 3개 물성·위치 조합 중 하나, 2개 지연 중 하나를 사용한다. 500 Hz에서 공구가 기준면을 통과한 시각과 골 간섭을 검사한다. 결과는 공개된 입력에서의 합성 동작 재현에 관한 것이다. 독립 신규 사례와 실측 조직의 검증은 별도 과제다.
