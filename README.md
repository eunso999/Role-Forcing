# Role-Forcing — MemRoPE 확장 config 정리

MemRoPE 원본에 role/cluster 기반 KV cache 압축을 얹으면서 추가된 config를 정리한 문서입니다.
기준선은 커밋 `2a0428a`(MemRoPE 원본), 아래 내용은 현재 working tree 기준입니다.

---

## 1. KV cache 레이아웃

```
[ Sink S ] [ Memory N ] [ Recent R ] [ New B ] = local_attn_size
```

- `S` = `sink_size`
- `N` = `len(ema_alphas)` — **alpha 하나당 물리 memory frame 1장**
- `B` = `num_frame_per_block` (보통 3)
- `R` = **나머지로 자동 계산** (config로 지정하지 않음)

```python
# wan/modules/causal_model.py:700
dynamic_recent_frames = self.local_attn_size - self.sink_size - num_ema_frames - num_new_frames
```

따라서 config를 짤 때 지켜야 하는 식은:

```
local_attn_size = sink_size + len(ema_alphas) + R + num_frame_per_block
```

예시 (`local_attn_size: 12`, `sink_size: 3`, `num_frame_per_block: 3`):

| `ema_alphas` 길이 | Memory | Recent |
|---|---|---|
| 2 | 2 | 4 |
| 4 | 4 | 2 |
| 6 | 6 | 0 |

> ⚠️ **`recent_size`는 현재 구현에서 무시됩니다.** `self.recent_size`에 저장만 되고
> (`wan/modules/causal_model.py:497`) 어디에서도 읽히지 않습니다. config마다 값이
> 제각각(`0` / `2` / `4`)이지만 실제 동작 차이는 없습니다. Recent 길이를 바꾸려면
> `ema_alphas` 길이나 `local_attn_size`를 조정해야 합니다.

---

## 2. 추가된 `model_kwargs`

`utils/wan_wrapper.py:173-180`에서 새로 노출된 인자들입니다.

| 키 | 타입 / 기본값 | 적용 method | 의미 |
|---|---|---|---|
| `ema_alphas` | `list[float]` / `None` → `[ema_alpha_long, ema_alpha_short]` | `ema`, `cluster`, `role` | 물리 memory frame 수와 각 slot의 EMA rate. 리스트 길이가 곧 `N` |
| `ema_alphas_diag` | `list[float]` / `None` | `role` | diagonal(mask=True) head가 쓰는 rate |
| `ema_alphas_nondiag` | `list[float]` / `None` | `role` | non-diagonal(mask=False) head가 쓰는 rate |
| `nondiag_memory` | `'ema'` \| `'sink'` / `'ema'` | `role` | non-diag head의 memory slot 용도. `'sink'`면 최초 eviction 시점의 raw frame을 동결해 sink처럼 사용 |
| `head_types_csv` | path / `None` | `role` (필수) | layer×head 분류 CSV 경로 |
| `diag_threshold` | `float` / `None` | `role` | `None`이면 CSV의 `type` 컬럼 사용, 값이 있으면 `column >= threshold`로 재계산 |
| `head_types_column` | `str` / `'diag_share'` | `role` | 어떤 측정치로 head를 가를지 선택 |

`ema_alphas_diag` / `ema_alphas_nondiag`는 **길이가 `ema_alphas`와 반드시 같아야** 합니다
(`wan/modules/causal_model.py:1556-1560`, 다르면 `ValueError`).

### 확장된 기존 키

`compression_method`가 `'eviction' | 'ema'` → **`'cluster'`, `'role'` 추가**
(`wan/modules/causal_model.py:490`).

| 값 | 동작 |
|---|---|
| `eviction` | 가장 오래된 토큰을 FIFO로 버림 (원본) |
| `ema` | 공간 slot 단위 per-(h,w) EMA (MemRoPE 원본) |
| `cluster` | evict된 토큰을 가장 유사한 prototype에 hard-assign 후 EMA — **내용** 기준 merge |
| `role` | head별 분기. diagonal head는 per-(h,w) 공간 EMA, non-diag head는 cluster merge (또는 `nondiag_memory: sink`) |

---

## 3. head type별 memory slot 수를 다르게 주는 법

KV cache가 단일 텐서라 **모든 head는 같은 개수의 key frame을 봐야 합니다.**
그래서 head type별 "유효 memory 개수"는 alpha 값 **중복**으로 표현합니다. 같은 alpha는
같은 seed에서 출발해 영원히 bit-identical하므로, 한 memory를 두 번 읽는 것과 같습니다
(`wan/modules/causal_model.py:513-518`).

```yaml
ema_alphas:         [0.003, 0.01, 0.03, 0.1]   # 물리 4장 (모든 head 공통)
ema_alphas_diag:    [0.003, 0.003, 0.1, 0.1]   # diag head 유효 2 slot
ema_alphas_nondiag: [0.003, 0.01,  0.03, 0.1]  # non-diag head 유효 4 slot
```

---

## 4. head 분할 축 — `head_types_csv` / `head_types_column`

`load_head_types` (`wan/modules/causal_model.py:357`)가 CSV를 읽어
`[num_layers, num_heads]` bool mask를 만듭니다. **True = diagonal 경로**(per-(h,w) 공간 EMA).

현재 두 가지 축이 준비되어 있고, 두 축은 거의 직교라 전혀 다른 분할이 나옵니다.

| | `head_groups_sink0/head_types.csv` | `recent_mass/head_types.csv` |
|---|---|---|
| 컬럼 | `layer,head,diag_share,contrast,r2_abs,r2_disp,diagonality,type` | `layer,head,diag_share,recent_mass,type` |
| `type` 값 | `diagonal` / `non_diagonal` | `diagonal` / `spatial` |
| 측정 대상 | frame 내부 공간 구조 | attention이 recent frame에 쏠린 비중 |
| 쓰이는 컬럼 | `diag_share` (기본값) | `recent_mass` |
| 분할 결과 | diagonal 133 / non-diag 227 | diagonal 203 / spatial 157 |

### diag_share 기준 (기본)

```yaml
head_types_csv: attn_logs/head_groups_sink0/head_types.csv
diag_threshold: 0.5
# head_types_column 생략 → 기본값 'diag_share'
```

### recent_mass 기준

```yaml
head_types_csv: attn_logs/recent_mass/head_types.csv
head_types_column: recent_mass    # ← 반드시 명시
diag_threshold: 0.20              # recent_mass >= 0.20 → mask True (203 heads)
```

> ⚠️ **`head_types_column`을 빼면 조용히 잘못된 분할이 됩니다.** recent_mass CSV에도
> `diag_share` 컬럼이 들어 있어서, column 지정을 잊으면 에러 없이 공간 구조 기준으로 갈립니다.

> ⚠️ **의미가 뒤집힙니다.** `role` 모드에서 mask=True는 원래 "diagonal"을 뜻하지만,
> recent_mass 축에서는 "recent를 많이 읽는 head"가 됩니다. 즉 `ema_alphas_diag`가
> 사실상 `ema_alphas_recent_heavy`로 재해석됩니다. 변수명은 그대로이니 주의하세요.

### ablation 트릭

```yaml
diag_threshold: -1.0   # 모든 head가 diagonal → cluster 경로 완전 비활성
```

---

## 5. config 목록

### 기준선

| config | 레이아웃 | method |
|---|---|---|
| `configs/selfforcing/memrope_*.yaml` | `[Sink 3][Mem 2][Recent 4][New 3]` | `ema` |
| `configs/selfforcing/cluster_30s.yaml` | 동일 | `cluster` |
| `configs/selfforcing/default_*.yaml` | — | `eviction` |

### role 실험 (`local_attn_size: 12`, `sink_size: 3` 공통)

**memory 개수 sweep**

| config | Mem | Recent | 비고 |
|---|---|---|---|
| `role_30s.yaml` / `role_60s.yaml` | 2 | 4 | 기본 2-slot |
| `role_60s_mem4.yaml` / `role_120s_mem4.yaml` | 4 | 2 | |
| `role_120s_mem6.yaml` | 6 | 0 | Recent 없음 |

**diag_share 축 분할 sweep**

| config | diag slot | non-diag slot |
|---|---|---|
| `role_120s_diag2_nd4.yaml` | 2 | 4 |
| `role_120s_diag2_nd6.yaml` | 2 | 6 |
| `role_120s_diag4_nd2.yaml` | 4 | 2 |
| `role_120s_diag2_ndsink.yaml` | 2 | `nondiag_memory: sink` |
| `role_60s_mem4_alldiag.yaml` | — | `diag_threshold: -1.0` (ablation) |

**threshold sweep**: `role_60s_t0.3` / `role_60s_t0.6` / `role_120s_diag2_nd6_t010` / `_t020` / `_t030`

**recent_mass 축 sweep** (CSV·column·threshold 동일, alpha 배분만 다름. 물리 memory 항상 4장)

| config | recent-heavy head | recent-light head |
|---|---|---|
| `role_120s_recmass_2_2.yaml` | 2 slot | 2 slot |
| `role_120s_recmass_2_4.yaml` | 2 | 4 |
| `role_120s_recmass_4_2.yaml` | 4 | 2 |
| `role_120s_recmass_4_4.yaml` | 4 | 4 (분리 없음, 대조군) |
| `role_120s_recmass_t020.yaml` | 2 | 4 (`_2_4`와 동일 내용) |

---

## 6. config 외 추가 — attention logging

`inference.py:185-196`에 환경변수 게이트로 붙어 있습니다 (CLI surface는 원본 그대로).

```bash
ATTN_LOG_DIR=outputs/attn_logs/run1 ATTN_LOG_BLOCKS=20,30 \
  python inference.py --config_path configs/selfforcing/role_60s_mem4.yaml
```

prompt마다 `attn_idx{idx:05d}.npz`가 저장됩니다. `ATTN_LOG_BLOCKS` 기본값은 `30`.

관련 분석 스크립트:

| 스크립트 | 출력 |
|---|---|
| `scripts/plot_head_groups.py` | `head_types.csv` (8컬럼, diag_share 기준) + head sheet PNG |
| `scripts/plot_low_recent_heads.py` | `low_recent_heads.csv` (recent mass가 낮은 head만) + PNG |

---

## 7. 알려진 함정

1. **CSV 경로 불일치** — config는 `attn_logs/...`를 가리키는데 실제 파일은
   `outputs/attn_logs/...`에 있습니다. repo 루트에 `attn_logs/`도 심볼릭 링크도 없어
   그대로 돌리면 `FileNotFoundError`가 납니다.
   ```bash
   ln -s outputs/attn_logs attn_logs
   ```
   또는 config의 경로를 수정하세요.

2. **`recent_mass/head_types.csv`를 재생성하는 스크립트가 repo에 없습니다.**
   `plot_head_groups.py`는 8컬럼 diag CSV를, `plot_low_recent_heads.py`는 다른 스키마의
   `low_recent_heads.csv`를 씁니다. `layer,head,diag_share,recent_mass,type` 형식을 내는
   코드는 없습니다(애드혹으로 만든 것으로 보임). 이 축으로 실험을 이어가려면
   npz에서 head별 recent 구간 mass를 집계해 `head_groups_sink0`의 `diag_share`와
   join하는 스크립트를 복구해두는 것이 좋습니다.

3. **`recent_size`는 무시됩니다** (§1 참고).

4. **`role`에는 `head_types_csv`가 필수입니다.** 없으면
   `wan/modules/causal_model.py:806`에서 에러가 납니다.

---

## 8. 참고 문서

- `outputs/experiments_notes/PLAN_role_kv_cache.md`
- `outputs/experiments_notes/FINDINGS_role_kv_cache.md` — 특히 recent slot 제거 시 붕괴,
  `diag_share`가 "과거를 얼마나 쓰는가"를 담지 못한다는 관찰(74행)이 recent_mass 축의 동기입니다.
