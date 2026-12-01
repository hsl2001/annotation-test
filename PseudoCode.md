# PseudoCode.md

## 목적
- Seed GFF3의 기존 gene/transcript를 유지한 상태에서, CWT 특징 기반 K-means 판별로 추가 splice site 후보를 선별해 seed locus 내부의 추가 splicing form(alternative splicing isoform)을 주석한다.

## 입력
- 유전체 FASTA
- Seed GFF3
- CLI 옵션: `--k` (default: 4), `--k-cov` (default: 0.5), `--ss-radius` (default: 30)

## 출력
- `<input_basename>.polished.gff3`

## 표기법
- 모든 좌표는 1-based inclusive.
- `tx_seq[seqid][strand]`: `+`는 `genome[seqid]`, `-`는 `revcomp(genome[seqid])`.
- `to_genomic_interval(tx_start, tx_end, strand, L)`:
  - `+`: `[tx_start, tx_end]`
  - `-`: `[L - tx_end + 1, L - tx_start + 1]`

## 의사코드

### 1. 입력 파싱 및 Seed 보존
- FASTA를 대문자 정규화(`A/C/G/T` 외 `N`)한다.
- Seed GFF3의 모든 gene/mRNA/exon/CDS/UTR을 그대로 보존한다.
- 각 seed transcript의 인접 CDS/exon 사이에서 seed donor/acceptor(`(motif, role)`)와 seed start/stop codon, seed 최소 인트론 길이를 추출한다.
- 같은 `(seqid, strand)`에서 겹치는 seed gene 구간을 병합해 유전자좌(`loci`)를 구성한다.

### 2. Seed 주변 모집단 수집 및 CWT 특징 추출
- 서열별로 `CwtFeatureBank(radius=ss_radius)`를 구축한다.
- 모든 seed splice site의 `tx_start` 기준 `±ss_radius` window 합집합을 모집단 구간으로 구성하고, seed에 관찰된 `(motif, role)`의 occurrence를 스캔해 `is_seed_positive`를 표시한다.
- 각 occurrence의 dinucleotide 양쪽 위치에 대해 가닥 정규화 CWT 특징 벡터(48차원)를 추출하고 차원별 z-score 정규화한다.

### 3. K-means 기반 추가 Splice Site 판별
- 양성·음성 표본이 모두 존재하는 `(motif, role)`별로 `k_eff = min(k, len(X))`의 결정적 초기 중심(상위 주성분 분위수 분할) K-means를 수행한다.
- 클러스터별 `pos_fraction = seed_positive_count / size >= k_cov`이면 양성 클러스터로 판정한다.
- 양성 클러스터의 non-seed occurrence를 추가 splice site 후보로 채택하고, 모든 seed splice site를 함께 유지한다.

### 4. 유전자좌별 추가 Splicing Form 구성 (DAG / DP)
- 각 seed locus를 worker pool로 병렬 처리한다.
- Node: 해당 locus의 seed `start`, seed+추가 `donor`/`acceptor`, seed `stop`.
- Edge:
  - `S -> D`: `S.tx_end < D.tx_start`
  - `D -> A`: `D.tx_end < A.tx_start`, 길이 $\ge$ seed 최소 인트론 길이, seed에 관찰된 `(donor_motif, acceptor_motif)` 쌍
  - `A -> D`: `A.tx_end + 1 < D.tx_start`
  - `A -> T`: `A.tx_end < T.tx_start`
- State: `(node, phase)` (`phase = 누적 CDS 길이 % 3`).
  - 각 exon은 phase 기준 내부 in-frame stop codon이 부재해야 하며(마지막 stop codon 제외), `A -> T`에서 `new_phase == 0`인 경로만 허용한다.
- 기존 seed CDS chain과 다른 유효 splicing form 중 평균 부위 점수가 seed 기준 이상인 경로를 추가 isoform으로 수집하고, start/stop codon이 일치하는 seed transcript의 UTR을 승계한다.

### 5. GFF3 출력 및 검증
- `##gff-version 3`, `##sequence-region` 헤더를 출력한다.
- 기존 seed gene 하위에 추가 splicing form을 `<gene_id>.alt_N` mRNA로 병합하고 `(seqid, strand, CDS_chain)` 기준으로 중복을 제거한다.
- `(seqid, start, end, feature_type)` 고정 순서로 정렬해 출력하고, CDS 길이 3의 배수·내부 in-frame stop 부재·exon 비겹침을 검증한다.
