"""What Mental Sim can test, by the place on the body.

The first page is made from this list. A new bench needs an entry here, its own page and
a region in `assets/body/body.bin`. A new task of a bench needs only an entry.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    id: str  # without the version
    name: tuple[str, str]  # Korean and English
    about: tuple[str, str]
    url: str | None = None  # where operations can be watched
    open: bool = False  # a robot can be tested on it now


@dataclass(frozen=True)
class Bench:
    id: str
    region: str  # of the body
    name: tuple[str, str]
    place: tuple[str, str]
    url: str | None = None  # None until there is a page to open
    tasks: tuple[Task, ...] = ()


BENCHES = (
    Bench(
        id="spine",
        region="lumbar",
        name=("척추", "Spine"),
        place=("요추 L4", "Lumbar vertebra L4"),
        url="/spine",
        tasks=(
            Task(
                id="l4-laminotomy",
                name=("후궁 열기", "Open the lamina"),
                about=(
                    "뼈를 갈아 열고, 그 아래의 조직과 출혈을 판단합니다.",
                    "Mill through the bone, then judge the tissue and the bleeding.",
                ),
                url="/evaluation",
                open=True,
            ),
            Task(
                id="l4-flavectomy",
                name=("황색인대 제거", "Remove the ligamentum flavum"),
                about=(
                    "경막이 딸려 오지 않게 인대를 조금씩 잘라냅니다.",
                    "Bite the ligament away without taking the dura along.",
                ),
                url="/evaluation?set=flavectomy-2",
                open=True,
            ),
        ),
    ),
    Bench(
        id="face",
        region="face",
        name=("얼굴", "Face"),
        place=("얼굴 피부와 그 아래", "Facial skin and what lies beneath"),
        url="/face",
        tasks=(
            Task(
                id="cheek-vessels",
                name=("얼굴 혈관 레이저", "Laser on facial vessels"),
                about=(
                    "피부를 데지 않게 하면서 붉은 혈관을 닫습니다.",
                    "Close red vessels without burning the skin.",
                ),
            ),
        ),
    ),
)
