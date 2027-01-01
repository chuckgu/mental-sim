# 인터넷 연결 없이 연구용 평가 환경 설치하기

연구용 시험대 한 대에 옮기는 절차다. Ubuntu 24.04 ARM64, CPython 3.12와 venv, g++ 및 시스템 OpenGL 런타임을 준비한다. 화면을 사용할 때에는 WebGL2를 지원하는 브라우저가 필요하다. OS 패키지와 그래픽 드라이버, 브라우저, GPU는 키트에 포함되지 않는다. 충분한 디스크 공간과 쓰기 권한이 있는 최종 경로에 풀고 일반 사용자로 실행한다.

## 설치자

관리자가 전달한 체크섬을 신뢰할 수 있는 별도 경로에서 확인한다. 체크섬은 손상 탐지용이고 배포자 서명 기능은 없다. 새 폴더에 해당 키트 한 개와 같은 이름의 `.sha256`을 넣고 그 폴더에서 실행한다.

```bash
sha256sum -c DrillBench-*-linux-aarch64-cp312.tar.gz.sha256
tar -xzf DrillBench-*-linux-aarch64-cp312.tar.gz
cd DrillBench-*-linux-aarch64-cp312/
python3.12 -I -S release/research/check.py
./studio setup
./studio challenge --track quick --out example.json
./studio score example.json --out results.json
./studio verify --workers 4
./studio serve
```

[Studio](http://127.0.0.1:8780/spine)에서 **리더보드 → 정밀**을 열어 6개 기준 정책과 각 24회 실행을 확인한다. 첫 설정은 전용 가상 환경을 만들고, 키트 내부에서만 휠을 읽고, 체크섬으로 고정한 가공 CT 쌍과 첫 프레임을 검사한다. 파일이 바뀌면 원본 키트를 새 경로에 다시 푼다. 설치를 반복할 때도 추출 파일을 확인한다. 프로젝트와 결과물은 [별도 로컬 작업공간](WORKFLOWS.md)에서 보관하고 설치 경로를 변경하기 전에 백업한다.

`MANIFEST.sha256`은 압축 해제 직후의 파일을 검증한다. 이후 생성한 가상 환경, 컴파일 캐시, 프로젝트 결과는 명세에 포함하지 않는다. 원본 Git 저장소를 내려받아 실행할 때는 온라인 설치 절차를 사용한다.

## 키트 제작자

검토한 Git 커밋에서 실행한다. 소스만 묶으려면 첫 줄만 실행한다. 오프라인 키트는 대상 CPU와 같은 환경에서 다음 명령까지 실행한다. 원본이나 검토하지 않은 연구 데이터를 휠 폴더에 두지 않는다.

```bash
python3.12 -m release.research.build
./studio setup
.studio-env/bin/python -m pip download --only-binary=:all: --require-hashes \
    -r release/research/linux-cp312.lock -d .build/wheels
python3.12 -m release.research.build --wheels .build/wheels
```

- 결과는 `dist/studio-research`에 둔다. 기본 소스는 현재 `HEAD`의 Git 파일만 포함한다. 가공 입력은 두 공개 원본 목록과 `assets/studio/fixtures.json`에서 동시에 확인되는 파일만 추가한다. 원본 NIfTI, 환자 영상, 개인 작업공간, 실행 캐시를 묶지 않는다.
- `.studio-kit.json`에는 커밋, 버전, CPU, 공개 예제 목록, 패키지별 버전·다이제스트와 휠 내부 라이선스 파일 경로가 있다. `python3.12 -m zipfile -l wheelhouse/<filename>.whl`로 내부 원문 경로를 조회할 수 있다. 외부 이전 전에 [출처와 이용 조건](../../../NOTICE.md), OS·하드웨어 조건과 고객 환경의 재현 결과를 검토한다. 키트 작성으로 재배포 권리가 부여되지는 않는다.
- x86-64의 휠 해시를 제공한다. CPU별 실행과 수치 재현은 각각 독립적으로 검사해야 한다. 이 절차는 합성 과제 평가용이며 임상 검증이나 장비 제어를 포함하지 않는다.
