# 피부 광열 계산의 검증 자료

[호출법·시간·격자·사진](SKIN_LIGHT.md)에서 쓴 계수를 고정하고 아래 실험과 비교했다. 수송과 전도는 알려진 답에 맞았다. **혈관벽이나 표피의 온도 적분에서 사람이 보는 손상으로 넘어가는 관계는 검증되지 않았다.** 문헌의 종말점에 맞춰 계수나 문턱을 조절하지 않았다.

## 알려진 답과 독립 프로그램

빛의 입사와 윗면 반사에는 편광 평균 Fresnel 식과 Snell 법칙을 쓴다. 피부 안 굴절률은 1.37로 일정하다고 두었다. 산란은 Henyey–Greenstein, 비균일 매질의 자유행로는 두 깊이 구간별 소광계수 상한과 가상 충돌을 쓴다. 입사 광자 하나의 투과 무게를 2²⁹ 단위로 나눈다. 처음에는 충돌마다 흡수 몫을 기록하고 작은 무게가 남으면 흡수 또는 산란을 추첨한다. 각 경로는 반사·흡수·바닥 투과·옆면 유출 중 하나로 무게를 모두 돌려줘야 한다. 계산 한도를 넘긴 경로는 실패로 남긴다.

[평판 실험](../../../benchmarks/skin-transport.json)은 광자 1,048,576개를 32묶음으로 나눴다. [MCML 설명서 §6.1](https://omlc.org/software/mc/man_mcml.pdf#page=52)과 [Prahl 학위논문 인쇄면 35·39쪽](https://omlc.org/~prahl/pubs/pdf/prahl88.pdf#page=49)의 값을 확인했다. 양쪽 모두 흡수 10 cm⁻¹, 산란 90 cm⁻¹이다.

|시험|기준|계산|차이 / 표준오차|
|---|---:|---:|---:|
|van de Hulst, 0.02 cm, 등굴절률, g = 0.75, 반사|0.09739|0.097776|+1.38|
|같은 판의 투과|0.66096|0.660988|+0.07|
|Giovanelli, 반무한, n = 1.5, g = 0, 전체 반사|0.2600|0.259370|−1.88|

마지막 행은 정반사 0.04와 난반사 0.219370의 합이다. 설명서의 난반사 표기와 달리 Prahl의 표는 전체 반사를 명시한다. 세 값 모두 미리 정한 3표준오차 안이다.

별도 빈 폴더에서 원본 프로그램 둘을 받아 실행했다. 두께 1.6 mm, 10 µm 칸의 입력을 공유하고 100 µm 깊이 구간별 흡수 에너지를 합쳤다. 차이는 Σ|계산−외부| / Σ외부다. 두 대조에서 이 엔진은 각각 광자 4,194,304개를 썼다.

- [Wang·Jacques·Zheng의 MCML 1.2](https://omlc.org/software/mc/mcml/mcml-src/index.html)는 평행층, n = 1.37, 아래 면 굴절률 일치, 200만 개에서 **0.236%** 차이가 났다. 이 시험의 표피 상부 60 µm, 바닥층 10 µm, 진피 1.2 mm, 지방 0.33 mm는 공통 입력이다.
- [Jacques·Li의 mcxyz 2019년 7월판](https://omlc.org/software/mc/mcxyz/index.html)은 1 mm 빔, 사인 곡선을 따라가는 100 µm 혈관, 등굴절률, 4,680,801개에서 **0.273%** 차이가 났다. 혈액 흡수는 입사량의 7.391%와 7.370%였다. 음의 소수 좌표가 정수 변환에서 첫 칸으로 들어가는 영향을 줄이려고 외부 코드에 투명한 한 칸을 두르고 집계에서 뺐다.

[전도 시험](../../../benchmarks/skin-heat.json)에서 33°C 반무한 고체의 표면을 10°C에 고정했다. 50 ms 뒤 온도 하강을 23°C로 나눈 값은 erfc(z/√(4αt))다. 반지름 a = 0.1 mm인 무한 원기둥만 40°C 높게 놓으면 중심 온도차의 잔여 비는 1−exp(−a²/(4αt))다. 반감기 29.40 ms의 0.25~2배에서 비교했다. 칸을 20 → 10 → 5 µm로 줄일 때 정규화한 최대 절대 오차는 각각 0.0729 → 0.0180 → 0.0045%와 0.442 → 0.110 → 0.0267%였다.

## 물성과 가정

- [Tunnell 등, Applied Optics 2003, 표 1·2](https://coilab.caltech.edu/documents/26472/TunnellJ_2003_Appl_Opt_42_p1367.pdf#page=3)의 585 nm 피는 흡수 191 cm⁻¹, 산란 467 cm⁻¹, g = 0.99다. 흡수만 있는 100 µm 중앙 광로라면 투과 exp(−1.91) = 0.148, 앞 절반과 뒤 절반의 흡수비는 2.60이다. 산란까지 넣은 원형 관에서는 칸 10·5·2.5 µm에 2.23·2.21·2.21이었다. [앞뒤 흡수량](../../../benchmarks/skin-vessels.json)의 차이를 관 안에서 직접 푼다.
- 다른 파장에서는 [Bosschaart 등의 전혈 자료](https://ris.utwente.nl/ws/files/107289103/Bosschaart2014_Article_ALiteratureReviewAndNovelTheor.pdf)를 산소화와 탈산소화 75 대 25로 섞는다고 가정했다. 595 nm에서 66.2 cm⁻¹이다. [Roggan 등](https://doi.org/10.1117/1.429919)의 파장 의존성을 근사해 585 nm에서 λ^(−1.7)로 산란을 바꿨다. 진피의 배경 혈액량은 585 nm의 2.4 cm⁻¹을 기준으로 잡았다. 표피의 바탕 흡수, 멜라닌과 산란의 파장 의존성은 [Jacques](https://omlc.org/news/jan98/skinoptics.html), 지방은 [Shimojo 등 표 3](https://doi.org/10.1117/1.JBO.25.4.045002)에서 보간했다. [정오표](https://pmc.ncbi.nlm.nih.gov/articles/PMC7819376/pdf/)는 전혈 표 2의 수정이다.
- 초기 33°C, 표피·진피·혈액의 부피 열용량 4.32 MJ/(m³·K), 전도율 0.26·0.53·0.53 W/(m·K)는 위 Tunnell 모형에 두었다. 지방과 혈관벽은 [IT’IS 4.1](https://doi.org/10.13099/VIP21000-04-1)의 [기존 물성](../../../drillbench/studio/thermometry.py)을 썼다. 분사 중 −50°C와 4,000 W/(m²·K), 그 뒤 200 ms 동안 −26°C와 3,000, 공기 25°C와 10을 쓴다. 새 분사는 남은 냉매 자국을 교체한다.
- Ω = ∫ A exp(−E/RT) dt에서 T는 K다. 표피와 진피에는 [Tunnell 등 식 4와 참고문헌 43](https://coilab.caltech.edu/documents/26472/TunnellJ_2003_Appl_Opt_42_p1367.pdf#page=3)의 피부 전체 계수 A = 1.8×10⁵¹ s⁻¹, E = 327 kJ/mol을 똑같이 적용했다. Weaver·Stoll(1969)의 실험 시간 범위를 원문에서 확인하지 못했다. 각 층의 ms 응답은 별도 검증이 필요하다. 혈관벽은 [Agah 등](https://doi.org/10.1002/lsm.1900150205)의 5.6×10⁶³ s⁻¹, 430 kJ/mol이다. **사람 동맥 66~76°C, 15~1,500초에서 작은 혈관과 ms까지 외삽**했다. 혈액에도 광학 변화용으로 같은 식을 가정했다. 지방 손상식은 두지 않았다. 이 식들은 얼음이나 증기가 되는 열을 설명하지 않는다.

## 혈관 실험에서 무엇을 맞혔나

[입력과 계산](../../../scripts/research/skin_vessels.py) · [지름별 결과](../../../benchmarks/skin-vessels.json). 빛은 3차원에서 계산하고, 긴 관의 중앙을 평균해 열은 2.5 µm 단면에서 풀었다. 혈관벽 두께 5 µm와 흐르지 않는 피를 가정했다. 투명한 주변부는 피부에서의 산란을 없애고 진피의 열물성만 남겼다. 비교 대상은 서로 다르다.

**닭 배아막.** [Nelson 등 1995](https://escholarship.org/content/qt7xd3s9xk/qt7xd3s9xk.pdf)는 혈관 879개를 585 nm로 조사했다. 0.45 ms, 5 mm의 688개와 10 ms, 0.5 mm의 191개다. 한 자리에 30초마다 세 번 조사했다. 작은 혈관은 짧은 펄스, 큰 혈관은 긴 펄스에서 더 자주 손상됐다. 지름 50 µm, 짧은 한 발에서 3·4·5·6 J/cm²의 관찰 빈도는 43·45·40·45%였다. 계산의 벽 단면 중 Ω ≥ 1인 비율은 0·6·30·53%였다. **세기에 무관한 손상 빈도는 재현하지 못했다.** 벽 면적 비율을 혈관별 사건 확률로 읽을 수 없다.

관경 50·90·130 µm에 긴 펄스 7 J/cm²를 주면 계산 비율은 0·37·44%였다. 130 µm, 짧은 펄스 6 J/cm²도 49%였다. 원문에서 짧은 펄스 전체의 큰 혈관 손상은 15%였다. 짧은 빔도 중앙 0.5 mm만 비추는 근사를 썼다. 초기 37°C로 가정하고 종료 20 ms까지 적분했다. 세 번 대조는 잔열이 없고 Ω만 누적하는 경우다. 모든 조건에 100°C를 넘은 혈액 칸이 있었다. 유속, 응고로 바뀌는 광학 특성, 출혈과 24시간 뒤의 변화가 빠져 있다.

**사람 피부에서의 두 발.** [Dierickx 등 1995](https://escholarship.org/content/qt9tw2r4d6/qt9tw2r4d6_noSplash_2467b9a86cff73dd5dcedecc761c037a.pdf#page=3)는 다섯 명의 혈관 병변에서 자반을 관찰했다. 생검한 네 명의 평균 지름 24·29·39·58 µm를 각각 모의했다. 585 nm, 5 mm, 반대 방향 15° 입사, 첫 발은 각자의 한 발 문턱의 80%다. 계산은 깊이 0.30 mm, 0.30 ms 직사각형 펄스와 40 ms 열 이력을 썼다. 간격은 원문의 두 봉우리 사이 시간이다. 0.1 ms에서 두 펄스가 겹치는 동안에도 온도를 먼저 합치고 Ω를 적분했다.

|585 nm|한 발|0.1 ms 간격|1 ms|3 ms|10 ms|
|---|---:|---:|---:|---:|---:|
|자반 문턱의 평균 총량 J/cm²|3.3|3.9|4.8|5.3|5.5|
|벽의 최대 Ω = 1, 네 지름 평균 J/cm²|2.54|2.60|3.32|3.83|4.23|

간격이 길수록 더 많은 빛이 필요한 방향은 같았다. 10 ms와 한 발의 비는 1.66 대 실측 1.67이다. 0.1 ms는 1.02 대 1.18이며 절대량은 매번 낮았다. 자반과 벽 응고는 다른 관찰량이다.

**유리관과 파장.** [Kimel 등 2005](https://escholarship.org/content/qt4d896000/qt4d896000.pdf?t=piyjen#page=5)의 내경 100·200·337 µm, 1.5 ms에서 기포 발생 확률이 50%가 되는 문턱의 평균은 585·595·600 nm 순서로 8.7·11.9·9.4 J/cm²였다. 전혈 흡수를 발사 동안 고정하고 액체가 처음 100°C에 이르는 값을 대신 계산하면 2.79·6.20·9.88이다. **595 nm에서는 약 48% 낮고 파장에 따른 차이도 과대하다.** 초기 22°C와 [붕규산 유리](https://www.schott.com/-/media/project/onex/products/b/borofloat/downloads/schott-borofloat-technical-data-sheet-english-26032019.pdf)에 가까운 열물성을 가정했다. 실험의 337 µm 관은 소다석회 유리였다. 저자들이 제안한 발사 중 메트헤모글로빈 생성, 유리 굴절과 과열·기포 핵생성을 풀지 않았다. 오차 전부를 한 원인에 돌릴 수 없다.

## 표피와 냉각 실험

[표피 실험 코드](../../../scripts/research/skin_epidermis.py) · [두께·분포·펄스별 결과](../../../benchmarks/skin-epidermis.json). 같은 층이 옆으로 계속되는 경우에 한해 연필 빔의 흡수를 원판 안에서 적분했다. 빔 중앙의 5 µm 깊이 칸에서 측면 열유속을 무시했다. 냉각만 한 경우와 단위 입열의 온도 응답을 합친 뒤 매 시간 Ω를 새로 적분했다. 종료 50 ms 안에 처음 표피 어딘가에서 Ω = 1이 되는 입사량을 읽었다. 조직 검사, 색소 소실과 즉시 백화는 각각 다른 현상이다.

**멜라닌 흡수를 따로 잰 자료.** [Norvang 등 1997](https://escholarship.org/content/qt54d8m0g9/qt54d8m0g9.pdf)은 사람 피부 25자리의 반사율로 멜라닌 흡수를 따로 추정했다. 694 nm, 0.5 ms, 냉각 없는 조건에서 가린 피부와 햇볕에 노출된 피부에 각각 360·770 m⁻¹을 썼다. 저자들의 두께 100 µm를 70 µm로 바꿀 때 흡수를 100/70배로 올려 멜라닌 광학 두께를 보존했다. 조사하지 않은 아프리카계 피부의 저자 계산값은 대조에서 뺐다.

|부위|저색소 실측 J/cm²|즉시 백화 실측 J/cm²|100 µm 균일, Ω = 1|70·100 µm, 균일·바닥 농축 전체|
|---|---:|---:|---:|---:|
|가린 곳|26 (23~27)|41 (31~50)|11.98~15.06|7.66~15.06|
|노출된 곳|12 (8~26)|21 (12~31)|6.65~8.12|4.19~8.12|

2 mm와 5 mm 빔을 비교했다. 노출된 쪽의 문턱이 더 낮은 순서는 같지만 두 부위 모두 중앙값보다 이른 손상을 예측했다. 멜라닌의 총흡수를 보존해도 그 깊이 분포가 결과를 바꾼다.

**살아 있는 피부의 냉각.** [Tunnell 등 2003](https://doi.org/10.1001/archderm.139.6.743)은 복부 20명에 585 nm, 5 mm, 1.5 ms를 썼다. 200 ms보다 길게 분사하면 피부형 I~IV에서 30 J/cm²에도 표피가 보호됐다. V~VI는 8에서도 손상이 있었다. 모형에서 보통색과 진한 색을 대표하도록 놓은 멜라닌 3.5%와 25%의 Ω = 1은 무냉각에서 각각 4.68·1.66, 300 ms 분사에서 8.22·3.67이었다. 밝은 쪽에서 보호 효과를 크게 낮게 봤다.

**절제 피부의 냉각.** [Dai 등 2003 초록](https://doi.org/10.1002/lsm.10183)은 595 nm, 1.5~40 ms 실험에서 I~II가 15 J/cm²까지, 냉매를 쓰면 20까지 손상이 없었다고 보고했다. VI는 40 ms에 100 ms 분사를 해도 4에서 손상됐다. 우리 40 ms의 3.5% 조건은 5.69·12.59, 25% 냉각은 4.83이었다. 두 냉각 대조는 모두 지연 10 ms와 빔 5 mm, 평균 멜라닌 3.5·13.5·25%를 가정했다. 피부형과 이 분율은 일대일로 대응하지 않는다. 100·300 ms 분사 뒤 몇몇 칸은 발사 전 이미 각각 −8.5·−18.0°C였다. 얼음 생성과 냉각 자체의 손상이 빠져 있어 절대 문턱 해석에 한계가 있다.

**사후 피부에서의 보조 대조.** [Tunnell 등 2000 초록](https://pubmed.ncbi.nlm.nih.gov/11074515/)의 한 사람 피부 조직검사에서 585 nm, 1.5 ms일 때 40~100 ms 분사로 8~10 J/cm²에서 표피가 보호됐다. 100~250 ms로 늘리자 손상 문턱이 최고 30 J/cm²까지 올랐다. 위의 3.5% 가정으로 50·100·200 ms를 계산한 결과는 각각 6.11·6.86·7.71 J/cm²였다. 냉각을 늘렸을 때 문턱이 오르는 폭이 작았다. 사후 시편의 실제 멜라닌 비율과 조사 전 온도는 초록에서 확인하지 못했다.

**냉매 자국.** [Aguilar 등 2001, 그림 2와 표 1](https://intra.ece.ucr.edu/~gaguilar/PUBLICATIONS/J8.pdf)의 0.8 mm 노즐에서 70 ms의 최대 연속 피복 지름 23 mm를 기준으로 그때까지 면적이 시간에 비례한다고 가정했다. [Kelly 등 2003](https://escholarship.org/content/qt7373w1nz/qt7373w1nz.pdf)이 종이에서 잰 20·80 ms의 12·22 mm와 계산 12.29·23.00 mm를 견줬다. 18 mm 빔과 50 ms 분사에서 수직이면 계산상 전부 덮이고, 6° 기울이면 15.6%가 초승달 모양으로 남는다. 편심만 2·3 mm이면 각각 7.3·14.3%가 남는다. 자국이 남은 면적과 실제 화상 면적은 같다고 가정하지 않았다.

[별도 열 대조](../../../benchmarks/skin-view.json)에서는 595 nm, 10 mm, 6 ms, 6 J/cm², 30 ms 분사, 20 ms 지연, 6°의 같은 빔을 썼다. 균일한 표피 조각에 두 경우 모두 2.61815 J가 흡수됐다. 냉매 중심이 일치할 때와 어긋날 때 덮이지 않은 빔은 0%와 4.32%, 표피에서 Ω ≥ 1인 부피는 0%와 0.287%다. 두 경우 모두 0°C 아래로 내려간 칸도 있었다.

## 피부색과 응고 뒤의 관측

[Lu 등 2025](https://doi.org/10.1038/s41597-025-04857-5)의 [ISSA v4](https://doi.org/10.6084/m9.figshare.28228571.v4)에서 볼의 정반사 포함(SCI) 스펙트럼 2,511개를 골랐다. 개수는 스펙트럼 수다. 모형에도 표면 정반사를 더했다. 460~694 nm의 10개 파장에서 각 집단 평균과의 절대 차이를 평균했다. [계산값과 오차](../../../benchmarks/skin-spectrum.json)에는 원자료 곡선을 넣지 않았다.

|측정 L* 구간|스펙트럼 수|가정한 멜라닌|L* 실측 평균 → 계산|반사율 평균 절대 오차|
|---|---:|---:|---:|---:|
|60 이상|1,193|3.5%|63.4 → 60.1|7.1%p|
|45 이상 60 미만|1,068|13.5%|55.8 → 43.1|13.8%p|
|45 미만|250|25%|38.0 → 34.1|3.8%p|

세 구간 모두 694 nm에서 가장 크게 낮았다. 중간 구간은 23.2%p나 낮았다. 2 mm 아래의 빛은 나가면 돌아오지 않고, L*는 반사율로부터 나온 값이다. 이 자료로 사진에서 멜라닌 농도를 독립적으로 알아냈다고 말할 수 없다.

다음 관측과 다음 발에서는 칸마다 1−exp(−Ω)를 최대 17단계로 나눠 초기와 변화 뒤의 흡수·산란 사이를 보간한다. 한 발 안의 계수는 고정이다. 이산화한 광학 상태가 달라져야 빛의 경로가 달라지며, 색을 따로 덧칠하지 않는다.

- [사람 전혈의 느린 가열](https://lucris.lub.lu.se/ws/portalfiles/portal/5677759/2297481.pdf#page=8)에서 633 nm 환산 산란의 증가 39.3%를 썼다. g를 고정한 채 다른 파장에 같은 비율을 쓰는 것은 가정이다. [532 nm ms 조사](https://bmeoptics.engr.arizona.edu/papers/chemicalandstructuralchanges.pdf#page=7)의 산소헤모글로빈 중 메트헤모글로빈 전환 추정 70~80%를 참고해 변화 뒤 가시광 흡수는 초기 전혈과 [메트헤모글로빈 스펙트럼](https://www.npsg.uwaterloo.ca/data/blood.php)을 25 대 75로 섞었다. 농도 150 g/L를 가정했다. 1064 nm에서 메트헤모글로빈 흡수를 외삽하지 않는다.
- [돼지 진피의 열손상 실험](https://doi.org/10.1117/1.JBO.30.10.105003) 중 60°C, 2.5분, 542~576 nm에서 흡수 +26.7%, 환산 산란 +40.9%를 썼다. 실험에서 표준편차는 각각 56.9·36.7%p였다. 70°C에서는 오히려 두 평균이 낮아졌다. 표피와 혈관벽에 같은 비율을 쓰고 다른 파장과 ms로 옮긴 것은 가정이다. 사람 표피의 즉시 백화를 검증하는 계수는 확보하지 못했다.
- 사진은 정면 입사, 윗반구 전체 난반사로 계산한다. 실제 렌즈의 개구·광택·노출 자동 조절은 없다. CIE 2019, Vienna, [1931년 2° 표준 관측자](https://doi.org/10.25039/CIE.DS.xvudnb9b)와 [D65 광원](https://doi.org/10.25039/CIE.DS.hjfjmt59)을 사용했다. [변환 가중치](../../../drillbench/skin/reflectance.py)의 수치 배열은 두 자료를 1 nm 간격에서 선형 보간 기저와 적분하고 백색에 정규화해 변환했다. 이 파생 수치에는 원자료와 같은 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)이 적용된다.

## 다시 계산하기

저장소 맨 위에서 Studio의 Python 환경을 쓴다. 새 의존성은 없다. 단위 시험은 CPU에서 작은 칸으로 실행한다. 실험 명령의 기본 장치는 `cuda:0`이다. `--output`에 새 경로를 주면 원래 기록을 덮지 않는다.

```sh
python -m unittest discover -s tests -p 'test_research_skin*.py'
out=$(mktemp -d)
python -m scripts.research.skin_transport --output "$out/plates.json"
python -m scripts.research.skin_heat --output "$out/heat.json"
python -m scripts.research.skin_benchmark --output "$out/benchmark.json"
python -m scripts.research.skin_vessels --output "$out/vessels.json"
python -m scripts.research.skin_epidermis --output "$out/epidermis.json"
python -m scripts.research.skin_view --output "$out/view.json" \
  --image "$out/pair.png" --network-image "$out/network.png"
```

분광 대조는 ISSA v4의 `ISSA_17_Jan_2025_Yan_Lu.xlsx`(파일 52744241)를 별도로 받아 `python -m scripts.research.skin_spectrum "$xlsx" --output "$out/spectrum.json"`으로 실행한다. Figshare 메타데이터의 이용허락 필드가 비어 있어 파일과 개인별 자료는 배포하지 않는다.

외부 대조는 저장소 밖에서 한다. MCML은 University of Texas M.D. Anderson Cancer Center © 1992 표기를 유지한다. [OMLC 소스 안내](https://omlc.org/software/mc/mcml/mcml-src/index.html)는 내려받아 컴파일하는 방법을 제공한다. mcxyz는 Jacques와 Li가 [공개한 최소 묶음](https://omlc.org/software/mc/mcxyz/index.html)을 사용했다. 두 소스 모두 재배포를 포괄 허락하는 조항을 확인하지 못해 코드·실행 파일은 싣지 않았다. 아래에서 두 소스 디렉터리는 절대 경로로 지정한다. `mcml_src`는 원본 .h와 .c만 있는 디렉터리, `xyz_src`는 mcxyz.c를 푼 디렉터리다. MCML 복사본에서 함수가 반환하는 지역 배열의 수명과 main의 반환형만 고친다.

```sh
ref=$(mktemp -d)
python -m scripts.research.skin_transport --prepare "$ref"
cp "$mcml_src"/mcml.h "$mcml_src"/mcml*.c "$ref/"
(
  cd "$ref" || exit 1
  sed -i '191s/char buf/static char buf/' mcmlio.c
  sed -i 's/^char main(/int main(/' mcmlmain.c
  cc -O3 -o mcml-run mcml*.c -lm
  ./mcml-run layers.mci
)
cc -O3 -o "$ref/mcxyz" "$xyz_src/mcxyz.c" -lm
(cd "$ref" && ./mcxyz curve > curve.log)
python -m scripts.research.skin_transport --compare "$ref" --output "$out/transport.json"
```

다른 빈 폴더에 위 절차로 다시 설치해 얻은 깊이별 차이는 MCML 0.242%, mcxyz 0.236%였다. 외부 프로그램의 난수와 mcxyz의 시간제 광자 수는 실행마다 달라질 수 있다. 외부 계산에서 얻은 구간별 합과 광자 수를 함께 기록했다. 논문에서 실은 사진·표, 환자 사진, 원시 스펙트럼은 사용 예에 포함하지 않았다.
