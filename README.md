# macro-risk-dashboard

미국 금리가 왜 움직이고, 그 충격이 위험자산으로 번지고 있는지 보는 매크로 리스크 대시보드입니다.

> 지표 해석 프레임에 관한 정리이며 투자 자문이 아닙니다.

- **기준 문서**: [`DASHBOARD.md`](DASHBOARD.md)
- **화면**: [claude.ai 아티팩트](https://claude.ai/artifact/9RBKXFqm3J2NTvFSxBtVb7) (비공개, 소유자만 열람). `python weekly.py --page`로 만든 `page/dashboard.html`을 올립니다. 새로고침 예약 작업은 `python weekly.py --latest --page`로 최근 거래일 기준 화면을 다시 만듭니다(`DASHBOARD.md` 운영 절)
- **AI 신용 관찰 탭**: [`aicredit.py`](aicredit.py), [`data/`](data/). 오라클·브로드컴·엔비디아의 신용 위험을 참고로 보여 주며 판정, 국면, 성적표에는 쓰지 않습니다(`DASHBOARD.md` 6절)
- **자료 파일**: `data/ai_credit_sec.json`(SEC 공시 값 저장), `data/ai_credit_news.json`(보도된 CDS와 사건, 알림 기록), `data/ai_credit_manual.json`(공시에서 옮겨 적은 내용), `data/scorecard_rows.json`(성적표 채점 결과 누적, 화면을 만들 때 자동 갱신)
- **시험**: `python tests/test_offline.py`. 네트워크 없이 가상 자료로 판정 규칙, 기준일 맞춤, 유의 표기, 성적표, AI 신용 계산을 확인합니다
- **주간 기록**: [`records/`](records/). `python weekly.py --save`로 채웁니다(`FRED_API_KEY` 필요)
- **이전 작업 기록**: [`archive/`](archive/). 처음 설계(v1), 개정안(v2), 검토 보고서와 검증 스크립트를 참고용으로 보존합니다.
