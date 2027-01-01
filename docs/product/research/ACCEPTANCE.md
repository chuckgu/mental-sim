# 연구용 인수 시험

깨끗한 체크아웃에 전체 공개 시험대를 준비하고 별도 작업공간을 사용한다. 운영 중인 실험, 사용자 CT와 원본 영상을 시험 입력으로 사용하지 않는다. [자료와 의존성 안내](../../../NOTICE.md)를 함께 확인한다.

## 설치와 엔진

```bash
./studio setup
./studio doctor
.studio-env/bin/python -m unittest discover -s tests -v
./studio verify --workers 4
```

- 진단에서 준비한 CT와 현재 렌더링 장치를 확인한다. GPU가 없는 장비의 처리 시간은 별도로 기록한다.
- 빠른 검증 20회, 변동 조건 120회, 정밀 검증 144회의 재실행에서 저장된 결과와 검증값이 일치해야 한다. 284회는 같은 CT를 반복한 수다.
- [수치 검증](NUMERICS.md)과 [실측 입력 및 보정](CALIBRATION.md)의 대조군을 검토한다. 합성 보정 예제의 오차와 실제 시험대 실측을 분리해 보관한다.

## Chromium 사용자 흐름

브라우저 시험은 개발 환경에서 실행한다. 배포용 Python 환경에는 Playwright가 필요하지 않다. 같은 Python 의존성을 설치한 별도 가상 환경에 Playwright와 Chromium을 추가하고 저장소 최상위에서 실행한다.

```bash
python -m pip install playwright
python -m playwright install chromium
python -m scripts.check_studio_home --out .build/acceptance
python -m scripts.check_studio_research --out .build/acceptance
python -m scripts.check_studio_research --theme dark
python -m scripts.check_studio
```

`--axe /path/to/axe.min.js`를 붙이면 로컬 axe-core로 WCAG 2.0·2.1 A/AA 자동 규칙을 검사한다. 이 검사는 키보드 접근, 화면 읽기와 같은 수동 사용성 평가를 대체하지 않는다. `--out`을 생략하면 스크린샷과 예제 출력 파일을 남기지 않는다. `--theme dark`는 어두운 모드로 바꾼 뒤 같은 흐름을 반복하고, 새로고침 뒤에도 선택이 남는지 확인한다. 색과 모양의 규칙은 [화면 디자인](DESIGN.md)에 있다.

시험은 임시 서비스와 빈 프로젝트 목록을 만들고 종료 시 닫는다. 사용자 입력을 업로드하는 외부 서비스는 필요하지 않다.

|사용 흐름|확인할 결과|
|---|---|
|첫 화면에서 들어가기|몸이나 목록을 눌러 척추 벤치로 들어가고 표식으로 돌아오기, 옛 주소, 3D가 없는 브라우저|
|절삭 후 탐침과 무절삭 경로 비교|동일 시점의 하중 차이, 실제 렌더, 분기 비교표|
|데이터 교환|PNG 채널별 크기·비트 수, 5,251개 기계 샘플, ZIP 체크섬, PDF 출력|
|[공구 축 간섭](CONTACT.md)|CT 005 예제에서 첫 간섭 3.138초와 단면 표시, 실험 반력 및 강성 0 대조군 검토|
|기록 관리|v1을 열어 v3으로 저장, 새로고침 후 보관 및 복구|
|재실행|105개 명령 CSV를 다시 적용해 원래 점수와 비교, 경로 분기|
|[후퇴 검산](INTERVENTION.md)|지시 전후 명령 대기열, 500 Hz 간격, 새 경로 열기, 결과 JSON, 그래프 눈금 표시|
|시험대|합성 보정값 검토 및 적용, 공구 변경, 경사 시험대 재실행|
|일괄 평가|취소·재개, 원자료와 완료 수 대조, 정밀 기준 결과에서 개별 실행 열기|
|벤치마크|공개 예제 정책으로 제출, 로컬 재채점, 참가자명과 CSV 확인|
|화면|한국어·영어, 320·390·768·1024·1280·1500 px 폭에서 5개 화면 확인|

## 인수 판단

시험 기록에는 코드 커밋, 장비, 설치 및 준비한 CT, 실패한 조건을 함께 남긴다. 이 검사는 설치·조작·채점·교환의 재현성에 관한 것이다. 실제 물성, 수술 결과, 로봇 제어 안전성이나 판매 조건은 별도로 검토해야 한다.
