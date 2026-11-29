# 목표
CWT 특징의 splicing site 참/거짓 판별 능력을 기반으로, 
기존 gene annotator를 돌린 후에 이 툴을 돌리면
더 정확하게 exon-intron structure를 정의하면서도 alternative splicing을 잘 찾아내는
gene annotation polisher를 만드는 것이다.

# 정량목표
accuracy.py를 기반으로 truth와 비교했을 때
- seed gff3 (기존 gene annotator의 결과)보다 exon-segment level f1 score 가 10% 이상 증가할 것. => seed는 반드시 augustus/annevo/helixer 중 하나.
- arabidopsis 데이터에서 helixer, annevo를 넘을 것.
- 반드시 data/의 모든 데이터에서 exon-segment level f1 score 0.8 + transcript-CDS-chain level f1 score 0.6 넘길 것

# 금지사항
- 하이퍼파라미터, 상수, 상수 분기 조건 도입
- Seed annotation으로 truth 사용
- 주석, help, description 작성
- CWT 특징 제거
- 깊게 중첩된 코드 & 데드 코드
- 요청이 없는데 과거 코드 참고
- 명시적 명령 없이 AGENTS.md 수정

# 필수사항
- 매번 AGENTS.md 준수 여부 확인
- ruff 포맷팅, 린트 & 경고 제거
- uv 이용
- DRY 원칙 준수
- 의사결정은 '최대 단순성' 을 기준으로. 
- Augustus의 HMM state 종류 따를 것.
- 블록 기반 병렬화 적용할 것. 
- 탐색을 계속하라. 문제 구조에 대한 더 깊은 이해를 바탕으로 명확한 전략을 세워라.

# 스펙
SC (Student - Critic)
1. seed gff3 읽어서 ghmm 파라미터로 변환 (Student)
2. Student가 seed chain을 base로 고정하고 intron boundary 교체, exon skip, intron retention variant를 생성
3. Critic이 cwt 특징 (cwt_features)을 기반으로 스플라이싱(non-canonical 포함) 부위의 참/거짓을 판별해 variant 후보를 순위화
4. Student가 phase-aware ghmm full-chain score로 variant를 채점
5. seed chain보다 점수가 높은 variant로 교체하고, 근접한 variant를 isoform으로 추가
6. gene별 chain을 출력
