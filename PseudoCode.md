# PseudoCode.md

## 입력
- 유전체 FASTA (multi-sequence 가능)
- seed GFF3

## 출력
- `<input_basename>.polished.gff3`

## 하이퍼파라미터
- `min-ss-motif`: motif key가 K-means clustering 대상이 되기 위한 genome-wide 최소 발생 횟수. (default: 100)
- `ss-radius`: splice site dinucleotide 좌우 CWT window radius (bp). (default: 50)
- `st-radius`: candidate splice site로부터 start/stop codon을 탐색할 반경 (bp). (default: 300)
- `k`: K-means cluster 수. (default: 10)
- `k-cov`: positive cluster 판정을 위한 최소 positive fraction (`0 <= k-cov <= 1`). (default: 0.5)
- `max-gene-size`: start codon 시작부터 stop codon 끝까지의 최대 genomic span (bp). (default: 100000); DP의 window size
- `random-seed`: K-means 재현성을 위한 seed. (default: 42)
- `min-seed-overlap`: seed annotation과 chain 간의 최소 overlap 비율 (`0 <= min-seed-overlap <= 1`). (default: 0.5)
- `min-intron-length`: intron의 최소 길이 (bp). (default: 30)

> default는 일반적인 eukaryotic genome 기준이며, genome size와 데이터 규모에 따라 조정한다.

## 표기법
- 모든 coordinate는 1-based inclusive.
- `tx_seq[seqid][strand]`: transcript orientation sequence.
  - `+`: `genome[seqid]`
  - `-`: `revcomp(genome[seqid])`
- `to_tx_interval(plus_start, len, strand, L)`:
  - `+`: `[plus_start, plus_start + len - 1]`
  - `-`: `[L - plus_start - len + 2, L - plus_start + 1]`
- `to_genomic_interval(tx_start, tx_end, strand, L)`:
  - `+`: `[tx_start, tx_end]`
  - `-`: `[L - tx_end + 1, L - tx_start + 1]`

## 자료구조
- `seed_single_exon_genes`: seed GFF의 intron-less gene model
- `motif_keys`: `set((motif, strand, role))`
- `occurrences[key]`: `(seqid, tx_start, plus_start, strand, role, motif, feature_vector, is_seed_positive)`
- `candidate_sites`: `(seqid, tx_start, plus_start, strand, role, motif, score, source)`
- `chains`: transcript models

## 의사코드

### 1. 입력 파싱
- FASTA를 읽고 대문자로 변환한다. `A/C/G/T` 외 문자는 `N`으로 치환한다.
- seed GFF3를 읽고 transcript별 exon을 transcript orientation으로 정렬한다.
- 인접 exon 사이의 intron에서 donor/acceptor를 추출한다.
  - `donor.tx_start = intron_tx_start`
  - `donor.motif = tx_seq[seqid][strand][donor.tx_start : donor.tx_start+2]`
  - `acceptor.tx_start = intron_tx_end - 1`
  - `acceptor.motif = tx_seq[seqid][strand][acceptor.tx_start : acceptor.tx_start+2]`
  - `plus_start = to_genomic_interval(tx_start, tx_start+1, strand, L)[0]`
- intron이 없는 transcript는 `seed_single_exon_genes`에 저장한다.
- `motif_keys = set((motif, strand, role))`.

### 2. Seed splice site 주변 모집단에서 splice motif occurrence 수집
- seed splice site에서 관찰된 `(motif, strand, role)` key를 수집한다.
- 모든 seed splice site의 `tx_start` 주변 `ss-radius` window의 union을 모집단으로 한다.
- 각 key에 대해 `tx_seq`에서 motif occurrence 중 모집단에 속하는 것만 수집한다.
- `is_seed_positive = (seqid, tx_start, strand, role, motif) in seed_site_set`.
- `count[key] = len(occurrences[key])`.
- `clusterable[key] = count[key] > min-ss-motif`.

### 3. CWT feature 추출
- `clusterable` key에 대해서만 수행한다.
- `window = tx_seq[seqid][strand][tx_start - ss-radius : tx_start + 2 + ss-radius]`.
- window가 서열 경계를 넘으면 `N`으로 padding한다.
- `feature_vector = cwt_features(window)` (기본 `2 x 24 = 48`차원).
- per-dimension z-score normalization.

### 4. K-means 및 candidate site
- `clusterable` key별로 K-means를 수행한다.
  - `k_eff = min(k, len(X))`.
  - `random-seed` hyperparameter를 사용한다.
- cluster별 `pos_fraction = seed_positive_count / size`.
- `pos_fraction >= k-cov` → positive cluster.
- positive cluster의 occurrence → candidate (`source="cluster"`).
- negative cluster의 seed-positive occurrence → candidate (`source="seed"`).
- non-clusterable key의 seed-positive occurrence → candidate (`source="seed"`).
- `(seqid, tx_start, strand, role)` 기준으로 dedup한다.
- candidate site는 seed annotation과 방향이 같아야 한다. 

### 5. Start/stop codon 탐색
- donor site:
  - `tx_start - st-radius` ~ `tx_start - 1` 범위에서 `ATG`를 찾는다.
- acceptor site:
  - `tx_start + 2` ~ `tx_start + 1 + st-radius` 범위에서 `TAA`, `TAG`, `TGA`를 찾는다.
- 모든 탐색은 `tx_seq`에서 수행하므로 strand-aware하다.
- start/stop site를 `(seqid, tx_start, strand, codon)` 기준으로 dedup한다.

### 6. Chain 구성 (DAG / DP)
- Node: start, donor, acceptor, stop.
- Edge:
  - `S -> D`: `S.tx_end < D.tx_start`
  - `D -> A`: `D.tx_end < A.tx_start`, `A.tx_start - D.tx_start + 2 >= min-intron-length`, canonical pair
  - `A -> D`: `A.tx_end + 1 < D.tx_start`
  - `A -> T`: `A.tx_end < T.tx_start`
- DP state: `(node, phase)`, `phase = cumulative CDS length mod 3`.
  - `S -> D`: `first_exon_len = D.tx_start - S.tx_start`; `new_phase = first_exon_len % 3`
  - `D -> A`: `new_phase = phase`
  - `A -> D`: `middle_exon_len = D.tx_start - A.tx_end - 1`; `new_phase = (phase + middle_exon_len) % 3`
  - `A -> T`: `last_exon_len = T.tx_end - A.tx_end`; `new_phase = (phase + last_exon_len) % 3`, accept only if `0`
- Path score: `sum(site.score)`. Tie-break: canonical pair 우선, 그 다음 seed-supported site 우선.
- 각 exon은 해당 phase에서 in-frame stop codon을 포함하지 않아야 한다. last exon의 마지막 stop codon은 제외한다.
- DP는 start site별로 수행한다.
- start-stop 쌍별 best chain을 출력한다.
- Chain construction은 locus 단위로 병렬화한다 (section 12).
- Exon/CDS coordinate는 `to_genomic_interval`로 변환한다.
- CDS phase는 cumulative length `% 3`으로 계산한다.
- 해당 locus의 seed annotation과 50% 이상(hyperparameter, min-seed-overlap) 오버랩되는 chain들 만으로 탐색 범위 줄임. 

### 7. Single-exon gene
- seed single-exon gene은 seed와 동일하게 출력한다.
- seed single-exon gene과 겹치는 multi-exon chain은 seed를 우선하고 chain을 버린다.
  - 단, chain이 seed splice site를 2개 이상 공유하면 둘 다 유지한다.

### 8. UTR
- chain의 start/stop codon이 같은 `seqid`/`strand`에서 seed의 start/stop codon과 일치하면 seed UTR을 그대로 사용한다.
- 일치하지 않으면 UTR을 출력하지 않는다.

### 9. GFF3 출력
- `##gff-version 3`, `##sequence-region`을 출력한다.
- feature: `gene`, `mRNA`, `exon`, `CDS`, `five_prime_UTR`, `three_prime_UTR`.
- `ID` / `Parent`, `phase`, `strand`, 1-based inclusive coordinate를 사용한다.
- seed ID가 있으면 유지하고, 새 model은 `novel_gene_N`, `novel_mrna_N`을 사용한다.
- 같은 `seqid`/`strand`에서 genomic interval이 겹치는 chain은 하나의 gene으로 묶고, 각 chain은 mRNA isoform으로 출력한다.
- `seqid`, `start`, `end`, feature type 순으로 정렬한다.
- validation:
  - 모든 `Parent` ID 존재.
  - CDS length 합이 3의 배수.
  - first CDS 시작이 start codon.
  - last CDS 끝이 stop codon.
  - CDS 내부에 in-frame stop codon이 없음 (last stop codon 제외).
  - transcript 내 exon이 겹치지 않음.

### 10. 평가
- `accuracy.py`를 이용한다.

### 11. 경계 / 예외
- `len(X) == 0`이면 해당 key는 skip한다.
- empty cluster는 drop한다.
- malformed GFF line은 warning 후 skip한다.
- seed `seqid`가 FASTA에 없으면 error.
- boundary window는 `N` padding한다.

### 12. 유전자별 병렬처리

- Candidate site와 start/stop site가 확정된 후, genome을 **locus** 단위로 분할한다.
  - seed gene이 있는 경우: 해당 gene의 `[start - padding, end + padding]`을 locus로 사용한다.
    - `padding = st-radius`.
    - 같은 `seqid`/`strand`에서 seed gene locus가 겹치면 하나의 locus로 merge한다.
  - seed gene이 없는 intergenic region: candidate site를 `max-gene-size` 간격으로 connected component로 묶어 locus를 만든다.
- 각 candidate site/start-stop site는 **하나의 locus에만** 배정한다.
  - 여러 locus에 걸치면 seed gene과의 overlap이 가장 큰 locus에 배정한다.
- 병렬 실행:
  - locus list를 worker pool에 분배한다.
  - 각 worker는 read-only `genome`, `candidate_sites`, `start_sites`, `stop_sites`를 공유하고, 해당 locus 범위 안에서만 DAG/DP, chain scoring, UTR, GFF3 record 생성을 수행한다.
  - worker는 locus별 `chains`와 GFF3 records를 반환한다.
- merge:
  - 모든 worker 결과를 합친다.
  - `(seqid, strand, start_codon, stop_codon, splice_sites)` 기준으로 dedup한다.
  - gene grouping, overlap resolution, sorting, validation을 수행한다.
- 결정성:
  - locus 순서와 worker 결과 merge 순서를 고정한다.
